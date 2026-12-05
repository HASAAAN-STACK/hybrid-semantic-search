"""Benchmark BM25 vs dense vs hybrid vs hybrid+rerank on the labelled query set.

Usage:  python evaluate.py           (writes results.md)
"""

from __future__ import annotations

import json
from pathlib import Path

from search.engine import HybridSearch
from search.metrics import evaluate

DATA = Path(__file__).parent / "data"
MODES = [("BM25 (keyword)", "bm25", False), ("Dense (embeddings)", "dense", False),
         ("Hybrid (RRF)", "hybrid", False), ("Hybrid + cross-encoder rerank", "hybrid", True)]


def run(k: int = 3) -> dict[str, dict[str, float]]:
    docs = json.loads((DATA / "corpus.json").read_text())
    queries = json.loads((DATA / "queries.json").read_text())
    qrels = {q["q"]: set(q["relevant"]) for q in queries}
    engine = HybridSearch(docs)
    table = {}
    for label, mode, rerank in MODES:
        results = {q: [h.id for h in engine.search(q, k=10, mode=mode, rerank=rerank)] for q in qrels}
        table[label] = evaluate(results, qrels, k=k)
    return table


def to_markdown(table: dict[str, dict[str, float]]) -> str:
    cols = list(next(iter(table.values())).keys())
    lines = ["| Method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {m} | " + " | ".join(f"{v[c]:.3f}" for c in cols) + " |" for m, v in table.items()]
    return "\n".join(lines)


if __name__ == "__main__":
    md = to_markdown(run())
    print(md)
    Path("results.md").write_text(md + "\n")
