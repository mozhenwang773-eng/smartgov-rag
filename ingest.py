import os
import fitz  # PyMuPDF
import chromadb

DATA_DIR = "data"
DB_DIR = "chroma_db"
CHUNK_SIZE = 500      # 每块 500 字
CHUNK_OVERLAP = 80    # 相邻两块重叠 80 字

def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def main():
    client = chromadb.PersistentClient(path=DB_DIR)
    # 每次重新入库前先清空旧集合，防止重复存入
    try:
        client.delete_collection("gov_docs")
    except Exception:
        pass
    collection = client.create_collection(name="gov_docs")

    doc_id = 0
    for filename in os.listdir(DATA_DIR):
        if not filename.lower().endswith(".pdf"):
            continue
        filepath = os.path.join(DATA_DIR, filename)
        pdf = fitz.open(filepath)
        print(f"正在解析: {filename}（共 {len(pdf)} 页）")

        for page_num in range(len(pdf)):
            page_text = pdf[page_num].get_text("text").strip()
            if not page_text:
                continue
            chunks = split_text(page_text)
            for chunk in chunks:
                doc_id += 1
                collection.add(
                    ids=[f"chunk_{doc_id}"],
                    documents=[chunk],
                    metadatas=[{"source": filename, "page": page_num + 1}],
                )
        pdf.close()

    print(f"\n入库完成！共存入 {doc_id} 个文本块到 {DB_DIR}/")

    # 立刻做一次检索测试
    query = input("\n请输入一个你想在文档里搜的问题（回车测试）：")
    results = collection.query(query_texts=[query], n_results=3)
    print("\n--- 检索到的最相关 3 段原文 ---")
    for i, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0]), 1):
        print(f"\n[{i}] 出处：{meta['source']} 第 {meta['page']} 页")
        print(doc[:200] + ("..." if len(doc) > 200 else ""))

if __name__ == "__main__":
    main()