import os
import re
import chromadb
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

# 1. 基础配置与环境变量
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

st.set_page_config(page_title="智治问答 SmartGov-RAG", page_icon="📘", layout="wide")
st.title("📘 智治问答（SmartGov-RAG）")
st.caption("企业级混合检索问答系统 · 支持动态上传/更新文档、元数据过滤与防幻觉溯源")

# 【模块 1】智能段落切块（消除短尾碎块）
def smart_chunk_text(text, max_chars=550, min_tail=150):
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks, buf = [], ""
    for p in paragraphs:
        if len(buf) + len(p) <= max_chars:
            buf = f"{buf}\n{p}".strip()
        else:
            if buf:
                chunks.append(buf)
            # 若单个段落超过 max_chars，再做保底切分
            while len(p) > max_chars:
                chunks.append(p[:max_chars])
                p = p[max_chars - 80:]
            buf = p
    if buf:
        # 尾部碎块过短时合并进上一块，避免 BM25 短文本偏置
        if chunks and len(buf) < min_tail:
            chunks[-1] = f"{chunks[-1]}\n{buf}"
        else:
            chunks.append(buf)
    return chunks

# 中文简易分词（单字 + 双字）
def tokenize_zh(text):
    clean = re.sub(r"\s+", "", text.lower())
    return list(clean) + [clean[i:i+2] for i in range(len(clean) - 1)]

# 【模块 2】连接数据库与缓存管理
@st.cache_resource
def get_collection():
    db_client = chromadb.PersistentClient(path="./chroma_db")
    cols = db_client.list_collections()
    if cols:
        col_name = cols[0].name if hasattr(cols[0], "name") else str(cols[0])
        return db_client.get_collection(col_name)
    return db_client.get_or_create_collection("smartgov_docs")

def load_all_chunks(collection):
    data = collection.get(include=["documents", "metadatas"])
    return data["documents"] or [], data["metadatas"] or []

# 【模块 3】网页端动态解析、防扫描件检测、旧数据覆盖入库
def ingest_uploaded_pdf(collection, uploaded_file):
    filename = uploaded_file.name
    pdf_bytes = uploaded_file.getvalue()
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    total_chars = 0
    new_docs, new_metas, new_ids = [], [], []
    for page_num, page in enumerate(doc, 1):
        text = page.get_text().strip()
        total_chars += len(text)
        if not text:
            continue
        for c_idx, chunk in enumerate(smart_chunk_text(text)):
            new_docs.append(chunk)
            new_metas.append({"source": filename, "page": page_num})
            new_ids.append(f"{filename}_p{page_num}_c{c_idx}")

    # 扫描件兜底拦截
    if total_chars < 20 or not new_docs:
        return 0, "检测到该 PDF 几乎无可选中文字，疑似纯图片扫描件，请先 OCR 或更换文字版 PDF。"

    # 旧数据更新：若同名文档已存在，先删除旧切片再写入新切片，防止新旧版本打架
    existing = collection.get(where={"source": filename})
    if existing and existing["ids"]:
        collection.delete(where={"source": filename})

    collection.add(documents=new_docs, metadatas=new_metas, ids=new_ids)
    return len(new_docs), f"成功入库《{filename}》，共切分 {len(new_docs)} 个文本块（旧版本已自动覆盖）。"

# 【模块 4】支持“检索前元数据过滤”的加权混合检索
def search_chunks(collection, all_docs, all_metas, query, mode, scope, top_k=4):
    # 按文档范围过滤（模拟部门/权限隔离）
    if scope == "全部文档":
        scoped_docs, scoped_metas = all_docs, all_metas
        where_filter = None
    else:
        pairs = [(d, m) for d, m in zip(all_docs, all_metas) if m.get("source") == scope]
        scoped_docs = [p[0] for p in pairs]
        scoped_metas = [p[1] for p in pairs]
        where_filter = {"source": scope}

    if not scoped_docs:
        return [], []

    real_k = min(top_k, len(scoped_docs))
    fetch_k = min(20, len(scoped_docs))

    if mode == "仅向量检索":
        res = collection.query(query_texts=[query], n_results=real_k, where=where_filter)
        return res["documents"][0], res["metadatas"][0]

    # 加权混合检索（BM25 0.75 + 向量 0.25，k=10）
    vec_res = collection.query(query_texts=[query], n_results=fetch_k, where=where_filter)
    bm25 = BM25Okapi([tokenize_zh(d) for d in scoped_docs])
    bm25_scores = bm25.get_scores(tokenize_zh(query))
    bm25_top_idx = sorted(range(len(scoped_docs)), key=lambda i: bm25_scores[i], reverse=True)[:fetch_k]

    rrf, meta_map = {}, {}
    for rank, (doc, meta) in enumerate(zip(vec_res["documents"][0], vec_res["metadatas"][0]), 1):
        rrf[doc] = rrf.get(doc, 0) + 0.25 / (10 + rank)
        meta_map[doc] = meta
    for rank, idx in enumerate(bm25_top_idx, 1):
        doc = scoped_docs[idx]
        rrf[doc] = rrf.get(doc, 0) + 0.75 / (10 + rank)
        meta_map[doc] = scoped_metas[idx]

    ranked_docs = sorted(rrf.keys(), key=lambda d: rrf[d], reverse=True)[:real_k]
    return ranked_docs, [meta_map[d] for d in ranked_docs]

# ================= 侧边栏：文档管理 + 检索参数 =================
collection = get_collection()
all_docs, all_metas = load_all_chunks(collection)
file_counts = {}
for m in all_metas:
    src = m.get("source", "未知文件")
    file_counts[src] = file_counts.get(src, 0) + 1
doc_list = sorted(file_counts.keys())

with st.sidebar:
    st.header("📂 知识库文档管理")
    uploaded = st.file_uploader("上传新 PDF（支持覆盖更新）", type=["pdf"])
    if uploaded and st.button("📥 解析并入库", use_container_width=True):
        with st.spinner("正在解析切块并写入向量库..."):
            cnt, msg = ingest_uploaded_pdf(collection, uploaded)
        if cnt > 0:
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

    if doc_list:
        st.caption(f"当前共 {len(doc_list)} 份文档 / {len(all_docs)} 个文本块：")
        for f in doc_list:
            st.markdown(f"- `{f}`（{file_counts[f]} 块）")
        del_target = st.selectbox("选择要删除的文档", doc_list)
        if st.button("🗑️ 删除选中文档", use_container_width=True):
            collection.delete(where={"source": del_target})
            st.success(f"已删除《{del_target}》")
            st.rerun()
    else:
        st.warning("当前知识库为空，请先上传一份文字版 PDF。")

    st.divider()
    st.header("⚙️ 检索参数")
    search_scope = st.selectbox("检索范围（元数据过滤）", ["全部文档"] + doc_list)
    search_mode = st.radio("检索模式", ["加权混合检索（BM25+向量）", "仅向量检索"])
    top_k = st.slider("检索参考段数 (Top-K)", min_value=1, max_value=8, value=4)
    if st.button("清空对话记录", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ================= 主界面：对话交互 =================
llm_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("查看本次检索到的原始参考段落"):
                for s in msg["sources"]:
                    st.markdown(s)

if user_query := st.chat_input("输入你想在文档里查询的问题..."):
    if not all_docs:
        st.warning("请先在左侧上传至少一份文字版 PDF 文档。")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    docs, metas = search_chunks(
        collection, all_docs, all_metas, user_query, search_mode, search_scope, top_k=top_k
    )

    context_blocks, source_display = [], []
    for idx, (doc, meta) in enumerate(zip(docs, metas), 1):
        src = meta.get("source", "未知文件")
        page = meta.get("page", "?")
        context_blocks.append(f"[资料{idx} | 出处：{src} 第{page}页]\n{doc}")
        source_display.append(f"**[{idx}] {src} 第 {page} 页**\n\n{doc}")

    system_prompt = (
        "你是一名严谨的知识库问答助手。请严格遵循以下规则：\n"
        "1. 只能根据下方提供的【参考资料】回答，严禁使用“结合规则”“根据常识”等方式补充参考资料中未明确出现的数字或条款。\n"
        "2. 回答结尾必须注明信息出处（例如：来源：《文件名》第X页）。\n"
        "3. 如果【参考资料】中没有直接写出答案或具体数值，必须直接回复："
        "“当前检索到的参考资料中未包含该问题的直接依据，无法作答。”"
    )
    user_prompt = f"【参考资料】\n" + "\n\n".join(context_blocks) + f"\n\n【用户问题】\n{user_query}"

    with st.chat_message("assistant"):
        with st.spinner("正在检索知识库并生成回答..."):
            resp = llm_client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )
            answer = resp.choices[0].message.content

        st.markdown(answer)
        with st.expander("查看本次检索到的原始参考段落"):
            for s in source_display:
                st.markdown(s)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": source_display}
    )