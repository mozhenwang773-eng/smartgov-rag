import re
import chromadb
from rank_bm25 import BM25Okapi

TEST_CASES = [
    ("标准三对三篮球场地的面积尺寸是多少", "15米"),
    ("每支球队最多由几名队员组成", "4名"),
    ("圆弧线以外投中计几分", "2分"),
    ("常规比赛时间是多少分钟", "10分钟"),
    ("常规时间率先得多少分直接获胜", "21分"),
    ("决胜期率先得几分获胜", "2分"),
    ("球队累计犯规达到几次进入全队犯规处罚状态", "6次"),
    ("全队累计第10次犯规怎么判罚", "2次罚球和球权"),
    ("进攻时间为多少秒", "12秒"),
    ("圆弧线内背向球篮持球或运球超过几秒违例", "5秒"),
    ("每支球队有几次暂停机会", "1次暂停"),
    ("每次暂停持续多少秒", "30秒"),
    ("球队提出申诉需要支付多少美元费用", "200美元"),
    ("队员累计几次违反体育运动精神犯规会被取消比赛资格", "2次"),
    ("12岁以下组别比赛球篮高度降至多少米", "2.60米"),
]

def tokenize_zh(text):
    clean = re.sub(r"\s+", "", text.lower())
    return list(clean) + [clean[i:i+2] for i in range(len(clean) - 1)]

db_client = chromadb.PersistentClient(path="./chroma_db")
cols = db_client.list_collections()
col_name = cols[0].name if hasattr(cols[0], "name") else str(cols[0])
collection = db_client.get_collection(col_name)

all_data = collection.get(include=["documents", "metadatas"])
all_docs = all_data["documents"]
bm25 = BM25Okapi([tokenize_zh(d) for d in all_docs])

def vector_search(query, top_k=3):
    return collection.query(query_texts=[query], n_results=top_k)["documents"][0]

def bm25_search(query, top_k=3):
    scores = bm25.get_scores(tokenize_zh(query))
    top_idx = sorted(range(len(all_docs)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [all_docs[i] for i in top_idx]

# 【核心调优】加权 RRF：BM25 权重 0.75 + 向量权重 0.25，平滑常数 k=10
def hybrid_search(query, top_k=3, w_vec=0.25, w_bm25=0.75, k=10):
    fetch_k = min(20, len(all_docs))
    vec_docs = collection.query(query_texts=[query], n_results=fetch_k)["documents"][0]
    bm25_scores = bm25.get_scores(tokenize_zh(query))
    bm25_top_idx = sorted(range(len(all_docs)), key=lambda i: bm25_scores[i], reverse=True)[:fetch_k]

    rrf = {}
    for rank, doc in enumerate(vec_docs, 1):
        rrf[doc] = rrf.get(doc, 0) + w_vec / (k + rank)
    for rank, idx in enumerate(bm25_top_idx, 1):
        doc = all_docs[idx]
        rrf[doc] = rrf.get(doc, 0) + w_bm25 / (k + rank)

    return sorted(rrf.keys(), key=lambda d: rrf[d], reverse=True)[:top_k]

def is_hit(docs, keyword):
    key_clean = re.sub(r"\s+", "", keyword)
    return any(key_clean in re.sub(r"\s+", "", d) for d in docs)

v_hits = b_hits = h_hits = 0
print(f"开始评测：共 {len(TEST_CASES)} 道题（Top-3 召回命中率）\n")
for i, (q, kw) in enumerate(TEST_CASES, 1):
    v_ok = is_hit(vector_search(q, 3), kw)
    b_ok = is_hit(bm25_search(q, 3), kw)
    h_ok = is_hit(hybrid_search(q, 3), kw)
    v_hits += int(v_ok)
    b_hits += int(b_ok)
    h_hits += int(h_ok)
    print(f"[{i:02d}] 向量:{'✅' if v_ok else '❌'} | BM25:{'✅' if b_ok else '❌'} | 加权混合:{'✅' if h_ok else '❌'} | {q}")

n = len(TEST_CASES)
print("\n================ 最终评测结果 ================")
print(f"1. 仅向量检索 (默认模型) ：{v_hits}/{n} ({v_hits/n*100:.1f}%)")
print(f"2. 纯 BM25 关键词检索    ：{b_hits}/{n} ({b_hits/n*100:.1f}%)")
print(f"3. 加权混合检索 (调优后) ：{h_hits}/{n} ({h_hits/n*100:.1f}%)")
print(f"相比仅向量检索绝对提升    ：+{(h_hits - v_hits)/n*100:.1f} 个百分点")