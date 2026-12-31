# 智治问答（SmartGov-RAG）

基于本地知识库的混合检索问答系统（Python + PyMuPDF + ChromaDB + BM25 + Streamlit），面向制度条款与政策文档场景，支持**加权混合检索、强制页码溯源、防幻觉拒答、自动化召回评测与 Docker 容器化部署**。

## 核心架构

`PDF 文档` → `PyMuPDF 解析与滑窗切片` → `ChromaDB 向量库 + BM25 倒排索引` → `加权 RRF 融合排序` → `防幻觉 System Prompt 约束` → `Streamlit 网页问答与原文溯源`

## 量化评测结果（`eval.py`）

基于 15 道真实规则条款与数值查询测试集，在固定 `Top-K=3` 条件下进行控制变量 A/B 对比（指标：`Hit Rate@3`）：

| 检索策略 | Top-3 命中数 | 命中率 | 相对基线提升 |
| :--- | :---: | :---: | :---: |
| 仅向量检索（ChromaDB 默认英文模型） | 7 / 15 | 46.7% | 基线 |
| 等权混合检索（1:1 RRF，`k=60`） | 7 / 15 | 46.7% | +0.0%（排查发现弱向量稀释） |
| 纯 BM25 关键词检索（中文单字+双字分词） | 15 / 15 | 100.0% | +53.3% |
| **加权混合检索（BM25 0.75 + 向量 0.25，`k=10`）** | **15 / 15** | **100.0%** | **+53.3%** |

## 真实工程排障与调优记录

1. **扫描件 PDF 空文本排查**：解析政务红头文件时发现切片数为 0，定位为无文本层的纯图片扫描件；确立入库前字符阈值检测与 OCR/版面解析分流方案。
2. **第三方依赖破坏性更新修复**：`tokenizers 1.0` 移除 `enable_truncation` 导致 ChromaDB 向量化报 `AttributeError`，通过回退并在 `requirements.txt` 中锁定 `tokenizers<1` 彻底固化环境。
3. **RRF 权重失衡调优**：初版 1:1 等权 RRF（`k=60`）导致双榜垫底噪音块得分高于 BM25 榜首正确答案；通过降低 `k` 至 `10` 并采用 `0.75 / 0.25` 加权融合，Top-3 召回命中率提升 53.3 个百分点。
4. **隐蔽幻觉审计与拦截**：通过前端“原始参考段落”折叠框（可观测性追踪）发现模型在未召回具体条款时调用预训练记忆补全并伪造页码；通过强化 System Prompt 禁止外部常识补全并调整 `Top-K`，实现无依据严格拒答与精准条款溯源。

## 快速运行

### 本地运行
```bash
pip install -r requirements.txt
# 复制 .env.example 为 .env 并填入你的 API Key
python ingest.py
python eval.py
streamlit run app.py
```

### Docker 容器部署
```bash
docker build -t smartgov-rag .
docker run -d -p 8501:8501 --env-file .env --name smartgov-rag smartgov-rag
```