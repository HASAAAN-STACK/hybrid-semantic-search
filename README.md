# 🔍 Hybrid Semantic Search: BM25 + Embeddings + Re-ranking

The retrieval layer behind good RAG systems. This project combines **keyword search (BM25)** and **semantic vector search (sentence embeddings)** using **Reciprocal Rank Fusion**, then optionally **re-ranks** the top candidates with a **cross-encoder**. It ships with a labelled benchmark that measures each method's quality (Recall@3, MRR), and **CI re-runs that benchmark on every push**.

**Stack:** Python · sentence-transformers (all-MiniLM-L6-v2) · cross-encoder (ms-marco-MiniLM-L-6-v2) · rank-bm25 · NumPy · FastAPI. Runs on CPU with no API keys.

## Why hybrid?

| Query | BM25 alone | Embeddings alone |
|---|---|---|
| `XGBoost LightGBM` (exact terms) | ✅ strong | ⚠️ can miss rare names |
| `make an LLM answer from my own documents` (paraphrase) | ⚠️ no shared words | ✅ strong |

Fusion keeps candidates from both retrievers, and the cross-encoder then sorts that short-list precisely.

## Pipeline

```
query ─┬─► BM25 top-20 ──────┐
       │                     ├─► Reciprocal Rank Fusion ─► top-20 ─► cross-encoder rerank ─► top-k
       └─► dense top-20 ─────┘        score = Σ 1/(60 + rank)
```

## Benchmark

`python evaluate.py` scores four methods on `data/queries.json` (18 labelled queries over a 30-document ML knowledge base). Results from the latest GitHub Actions run:

| Method | Recall@3 | MRR |
|---|---|---|
| BM25 (keyword) | 0.944 | 0.944 |
| Dense (embeddings) | 0.889 | 0.866 |
| Hybrid (RRF) | 0.917 | 0.931 |
| **Hybrid + cross-encoder rerank** | **0.972** | **1.000** |

**What the numbers show:** on this small, keyword-rich corpus, BM25 alone is already strong, and plain RRF fusion lands between the two retrievers instead of beating both. The cross-encoder re-ranker is what lifts quality to the top, putting a relevant document first for every query (MRR 1.0). On larger or more paraphrase-heavy data, dense retrieval typically matters more. That is why the benchmark exists: measure on your own data before choosing a setup.

## Run

```bash
pip install -r requirements.txt
python evaluate.py                 # benchmark table
uvicorn api:app --port 8000        # GET /search?q=...&mode=hybrid&rerank=true
python -m pytest -q -s
```

## Use your own data
Replace `data/corpus.json` with your documents (`id`, `title`, `text`) and `data/queries.json` with labelled queries to measure quality on your own domain.
