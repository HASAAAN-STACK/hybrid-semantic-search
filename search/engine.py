"""Hybrid search engine: BM25 keyword search + dense vector search,
merged with Reciprocal Rank Fusion, optionally re-ranked by a cross-encoder."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are was were be by with as at from that this it its how what why which do does can".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Hit:
    id: str
    title: str
    text: str
    score: float


class HybridSearch:
    def __init__(self, docs: list[dict], embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 rerank_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.docs = docs
        texts = [f"{d['title']}. {d['text']}" for d in docs]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.encoder = SentenceTransformer(embed_model)
        self.emb = self.encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        self._rerank_name = rerank_model
        self._reranker = None
        self._texts = texts

    # ---- individual retrievers -------------------------------------------
    def bm25_rank(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:n] if scores[i] > 0]

    def dense_rank(self, query: str, n: int) -> list[int]:
        q = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return [int(i) for i in np.argsort(-(self.emb @ q))[:n]]

    # ---- fusion + rerank --------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = False, pool: int = 20) -> list[Hit]:
        if mode == "bm25":
            ranked = [(i, 1.0 / (r + 1)) for r, i in enumerate(self.bm25_rank(query, pool))]
        elif mode == "dense":
            ranked = [(i, 1.0 / (r + 1)) for r, i in enumerate(self.dense_rank(query, pool))]
        elif mode == "hybrid":
            ranked = rrf([self.bm25_rank(query, pool), self.dense_rank(query, pool)])[:pool]
        else:
            raise ValueError(f"unknown mode {mode}")

        if rerank and ranked:
            ranked = self._rerank(query, [i for i, _ in ranked])
        return [Hit(id=self.docs[i]["id"], title=self.docs[i]["title"], text=self.docs[i]["text"], score=round(float(s), 4))
                for i, s in ranked[:k]]

    def _rerank(self, query: str, ids: list[int]) -> list[tuple[int, float]]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self._rerank_name)
        scores = self._reranker.predict([(query, self._texts[i]) for i in ids])
        return sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
