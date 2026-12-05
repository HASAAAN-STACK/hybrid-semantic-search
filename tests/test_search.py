from search.engine import rrf, tokenize
from search.metrics import evaluate, reciprocal_rank


def test_rrf_rewards_docs_ranked_high_in_both_lists():
    fused = [d for d, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[0] == 1          # ranks 1 and 2
    assert set(fused) == {1, 2, 3, 4}


def test_tokenize_drops_stopwords():
    assert tokenize("What is the BM25 ranking?") == ["bm25", "ranking"]


def test_metrics():
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    scores = evaluate({"q": ["x", "y", "z"]}, {"q": {"y"}}, k=3)
    assert scores == {"recall@3": 1.0, "mrr": 0.5}


def test_end_to_end_benchmark():
    """Real models: hybrid search must reach a quality floor on the labelled set."""
    from evaluate import run, to_markdown

    table = run()
    print("\n" + to_markdown(table))
    assert table["Hybrid (RRF)"]["recall@3"] >= 0.7
    assert table["Hybrid + cross-encoder rerank"]["mrr"] >= 0.7
