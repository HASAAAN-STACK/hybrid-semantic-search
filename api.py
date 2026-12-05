"""Search API.  Run:  uvicorn api:app --port 8000   Docs: /docs"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query

from search.engine import HybridSearch

app = FastAPI(title="Hybrid Semantic Search API", version="1.0.0")


@lru_cache
def engine() -> HybridSearch:
    docs = json.loads((Path(__file__).parent / "data" / "corpus.json").read_text())
    return HybridSearch(docs)


@app.get("/search")
def search(q: str = Query(..., min_length=2), k: int = Query(5, ge=1, le=20),
           mode: Literal["bm25", "dense", "hybrid"] = "hybrid", rerank: bool = False):
    hits = engine().search(q, k=k, mode=mode, rerank=rerank)
    return {"query": q, "mode": mode, "rerank": rerank, "results": [h.__dict__ for h in hits]}
