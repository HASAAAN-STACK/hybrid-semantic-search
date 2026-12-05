"""Retrieval quality metrics."""

from __future__ import annotations


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def evaluate(results: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 3) -> dict[str, float]:
    n = len(qrels)
    return {
        f"recall@{k}": round(sum(recall_at_k(results[q], qrels[q], k) for q in qrels) / n, 3),
        "mrr": round(sum(reciprocal_rank(results[q], qrels[q]) for q in qrels) / n, 3),
    }
