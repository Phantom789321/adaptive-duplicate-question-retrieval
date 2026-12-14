
import pytest
import pandas as pd
import numpy as np

from src.tfidf import TFIDF
from src.evaluation import evaluate, aggregate_results


@pytest.fixture
def corpus():
    # At least 51 documents are required because
    # evaluate requires k >= 50 and TFIDF requires k < corpus size.
    documents = [
        "How to learn Python",
        "How to learn Java",
        "Python programming tutorial",
        "What is machine learning",
        "How to cook rice"
    ]

    documents += [
        f"Unrelated filler document {i}"
        for i in range(55)
    ]

    return pd.DataFrame({
        "_id": range(101, 101 + len(documents)),
        "text": documents
    })


@pytest.fixture
def queries():
    return pd.DataFrame({
        "_id": [1, 2, 3],
        "text": [
            "How to learn Python",
            "What is machine learning",
            "How to cook rice"
        ]
    })


@pytest.fixture
def qrels():
    return pd.DataFrame({
        "query-id": [1, 2, 3],
        "corpus-id": [101, 104, 105],
        "score": [1, 1, 1]
    })


@pytest.fixture
def retriever(corpus):
    return TFIDF(corpus)


@pytest.fixture
def results(retriever, queries, qrels):
    return evaluate(retriever, queries, qrels)


def test_single_query(retriever, queries, qrels):
    results = evaluate(
        retriever,
        queries.iloc[:1],
        qrels
    )

    assert len(results) == 1
    assert results.iloc[0]["query_id"] == 1


def test_multiple_queries(results, queries):
    assert len(results) == len(queries)

    assert results["query_id"].tolist() == queries["_id"].tolist()


def test_result_columns(results):
    expected_columns = {
        "query_id",
        "recall@5",
        "recall@10",
        "recall@50",
        "rr@10",
        "ndcg@10",
        "latency_ms",
        "retrieved_ids",
        "retrieved_scores",
        "reranked"
    }

    assert set(results.columns) == expected_columns


def test_perfect_retrieval(results):
    # Each query has an exact match in the corpus.
    metrics = [
        "recall@5",
        "recall@10",
        "recall@50",
        "rr@10",
        "ndcg@10"
    ]

    for metric in metrics:
        np.testing.assert_allclose(
            results[metric],
            1.0
        )


def test_correct_top_documents(results):
    expected_ids = [101, 104, 105]

    actual_ids = [
        ids[0] for ids in results["retrieved_ids"]
    ]

    assert actual_ids == expected_ids


def test_retrieved_candidate_count(results):
    for ids, scores in zip(
        results["retrieved_ids"],
        results["retrieved_scores"]
    ):
        assert len(ids) == 50
        assert len(scores) == 50


def test_retrieved_scores_sorted(results):
    for scores in results["retrieved_scores"]:
        scores = np.asarray(scores)

        assert np.all(scores[:-1] >= scores[1:])


def test_retrieved_ids_unique(results):
    for ids in results["retrieved_ids"]:
        assert len(ids) == len(set(ids))


def test_latency_valid(results):
    assert np.all(np.isfinite(results["latency_ms"]))
    assert np.all(results["latency_ms"] >= 0)


def test_metric_ranges(results):
    metrics = [
        "recall@5",
        "recall@10",
        "recall@50",
        "rr@10",
        "ndcg@10"
    ]

    for metric in metrics:
        assert np.all(results[metric] >= 0)
        assert np.all(results[metric] <= 1.0 + 1e-9)


def test_recall_monotonicity(results):
    assert np.all(
        results["recall@5"] <= results["recall@10"]
    )

    assert np.all(
        results["recall@10"] <= results["recall@50"]
    )


@pytest.mark.parametrize("k", [0, -1, 10, 49])
def test_invalid_k(retriever, queries, qrels, k):
    with pytest.raises(ValueError):
        evaluate(retriever, queries, qrels, k)


def test_missing_ground_truth(retriever, queries, qrels):
    incomplete_qrels = qrels[qrels["query-id"] != 3]

    with pytest.raises(ValueError):
        evaluate(retriever, queries, incomplete_qrels)


def test_evaluation_does_not_modify_inputs(
    retriever, queries, qrels
):
    original_queries = queries.copy(deep=True)
    original_qrels = qrels.copy(deep=True)

    evaluate(retriever, queries, qrels)

    pd.testing.assert_frame_equal(
        queries, original_queries
    )

    pd.testing.assert_frame_equal(
        qrels, original_qrels
    )


def test_aggregate_integration(results):
    summary = aggregate_results(results)

    assert summary["num_queries"] == 3

    metrics = [
        "mean_recall@5",
        "mean_recall@10",
        "mean_recall@50",
        "mrr@10",
        "mean_ndcg@10"
    ]

    for metric in metrics:
        assert summary[metric] == pytest.approx(1.0)


def test_aggregate_empty_results():
    with pytest.raises(ValueError):
        aggregate_results(pd.DataFrame())


def test_aggregate_controlled_values():
    results = pd.DataFrame({
        "query_id": [1, 2, 3, 4],
        "recall@5": [0.0, 0.5, 0.5, 1.0],
        "recall@10": [0.5, 0.5, 1.0, 1.0],
        "recall@50": [0.5, 1.0, 1.0, 1.0],
        "rr@10": [0.0, 0.5, 0.5, 1.0],
        "ndcg@10": [0.0, 0.4, 0.6, 1.0],
        "latency_ms": [10.0, 20.0, 30.0, 40.0],
        "reranked": [True, True, True, True]
    })

    summary = aggregate_results(results)

    assert summary["num_queries"] == 4

    assert summary["mean_recall@5"] == pytest.approx(0.5)
    assert summary["mean_recall@10"] == pytest.approx(0.75)
    assert summary["mean_recall@50"] == pytest.approx(0.875)
    assert summary["mrr@10"] == pytest.approx(0.5)
    assert summary["mean_ndcg@10"] == pytest.approx(0.5)

    assert summary["mean_latency_ms"] == pytest.approx(25.0)
    assert summary["p50_latency_ms"] == pytest.approx(25.0)
    assert summary["p95_latency_ms"] == pytest.approx(38.5)
    assert summary["p99_latency_ms"] == pytest.approx(39.7)


def test_aggregate_percentile_order(results):
    summary = aggregate_results(results)

    assert (
        0 <= summary["p50_latency_ms"]
        <= summary["p95_latency_ms"]
        <= summary["p99_latency_ms"]
    )


def test_aggregate_does_not_modify_results(results):
    original = results.copy(deep=True)

    aggregate_results(results)

    pd.testing.assert_frame_equal(results, original)



class MockRetriever:

    def __init__(self):
        self.call_count = 0

    def retrieve(self, query, k):
        self.call_count += 1

        return pd.DataFrame({
            "_id": list(range(101, 101 + k)),
            "score": np.linspace(1.0, 0.0, k)
        })


def test_model_independence(queries, qrels):
    retriever = MockRetriever()

    results = evaluate(retriever, queries, qrels)

    assert len(results) == len(queries)


def test_retrieve_called_once_per_query(queries, qrels):
    retriever = MockRetriever()

    evaluate(retriever, queries, qrels)

    assert retriever.call_count == len(queries)


def test_known_imperfect_ranking():
    retriever = MockRetriever()

    queries = pd.DataFrame({
        "_id": [1],
        "text": ["Test query"]
    })

    qrels = pd.DataFrame({
        "query-id": [1, 1, 1],
        "corpus-id": [102, 107, 130],
        "score": [1, 1, 1]
    })

    # Relevant documents appear at ranks 2, 7, and 30.

    results = evaluate(retriever, queries, qrels)
    row = results.iloc[0]

    assert row["recall@5"] == pytest.approx(1/3)
    assert row["recall@10"] == pytest.approx(2/3)
    assert row["recall@50"] == pytest.approx(1.0)
    assert row["rr@10"] == pytest.approx(0.5)

    dcg = 1 / np.log2(3) + 1 / np.log2(8)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)

    assert row["ndcg@10"] == pytest.approx(dcg / idcg)
