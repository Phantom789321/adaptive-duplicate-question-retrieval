
import pytest
from src.evaluation import recall_k, reciprocal_rank_k, ndcg_k


@pytest.mark.parametrize(
    "retrieved, ground_truths, k, expected",
    [
        ([1, 2, 3, 4, 5], {1, 2, 3}, 5, 1.0),
        ([4, 1, 2, 3, 5], {1, 2, 3}, 5, 1.0),
        ([1, 4, 5, 6, 7], {1, 2, 3}, 5, 1/3),
        ([4, 5, 6, 7, 8], {1, 2, 3}, 5, 0.0),
        ([1, 2, 3], {1, 2, 3}, 2, 2/3),
        ([1, 2], {1, 2, 3}, 5, 2/3),
        ([], {1, 2, 3}, 5, 0.0),
        ([1, 1, 1], {1, 2, 3}, 3, 1/3),
        ([4, 5, 1], {1}, 2, 0.0),
        ([1, 2, 3], {1}, 1, 1.0),
    ]
)
def test_recall_k(retrieved, ground_truths, k, expected):
    assert recall_k(retrieved, ground_truths, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    "retrieved, ground_truths, k, expected",
    [
        ([1, 2, 3, 4, 5], {1, 2, 3}, 5, 1.0),
        ([4, 1, 2, 3, 5], {1, 2, 3}, 5, 0.5),
        ([4, 5, 1, 2, 3], {1, 2, 3}, 5, 1/3),
        ([4, 5, 6, 7, 1], {1, 2, 3}, 5, 0.2),
        ([4, 5, 6, 7, 8], {1, 2, 3}, 5, 0.0),
        ([4, 5, 1], {1}, 2, 0.0),
        ([4, 1], {1, 2, 3}, 5, 0.5),
        ([], {1, 2, 3}, 5, 0.0),
        ([1, 2, 3], {1}, 1, 1.0),
        ([4, 1, 2], {1, 2}, 1, 0.0),
    ]
)
def test_reciprocal_rank_k(retrieved, ground_truths, k, expected):
    assert reciprocal_rank_k(
        retrieved, ground_truths, k
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "retrieved, ground_truths, k, expected",
    [
        ([1, 2, 3, 4, 5], {1, 2, 3}, 5, 1.0),
        ([4, 1, 2, 3, 5], {1, 2, 3}, 5, 0.73282862),
        ([1, 4, 5, 6, 7], {1, 2, 3}, 5, 0.46927873),
        ([4, 5, 6, 7, 1], {1, 2, 3}, 5, 0.18154179),
        ([4, 5, 6, 7, 8], {1, 2, 3}, 5, 0.0),
        ([1, 2, 3], {1, 2, 3}, 2, 1.0),
        ([1, 2], {1, 2, 3}, 5, 0.76536064),
        ([], {1, 2, 3}, 5, 0.0),
        ([4, 1], {1}, 5, 0.63092975),
        ([4, 5, 1], {1}, 2, 0.0),
    ]
)
def test_ndcg_k(retrieved, ground_truths, k, expected):
    assert ndcg_k(
        retrieved, ground_truths, k
    ) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "metric",
    [recall_k, reciprocal_rank_k, ndcg_k]
)
@pytest.mark.parametrize(
    "retrieved, ground_truths, k",
    [
        ([1, 2, 3], set(), 5),
        ([1, 2, 3], {1, 2}, 0),
        ([1, 2, 3], {1, 2}, -1),
        ([], set(), 0),
    ]
)
def test_invalid_parameters(metric, retrieved, ground_truths, k):
    with pytest.raises(ValueError):
        metric(retrieved, ground_truths, k)


@pytest.mark.parametrize(
    "metric",
    [recall_k, reciprocal_rank_k, ndcg_k]
)
def test_metric_range(metric):
    retrieved = [4, 1, 5, 2, 6, 3]
    ground_truths = {1, 2, 3}

    for k in range(1, len(retrieved) + 1):
        result = metric(retrieved, ground_truths, k)
        assert 0.0 <= result <= 1.0 + 1e-9


def test_recall_monotonicity():
    retrieved = [4, 1, 5, 2, 6, 3]
    ground_truths = {1, 2, 3}

    scores = [
        recall_k(retrieved, ground_truths, k)
        for k in range(1, len(retrieved) + 1)
    ]

    assert scores == sorted(scores)


def test_metrics_do_not_modify_inputs():
    retrieved = [4, 1, 5, 2, 3]
    ground_truths = {1, 2, 3}

    original_retrieved = retrieved.copy()
    original_ground_truths = ground_truths.copy()

    for metric in [recall_k, reciprocal_rank_k, ndcg_k]:
        metric(retrieved, ground_truths, 5)

    assert retrieved == original_retrieved
    assert ground_truths == original_ground_truths


def test_tfidf_query_318():
    # Simulate the earlier TF-IDF retrieval example,
    # where the only known duplicate appears at rank 10.
    retrieved = [1, 2, 3, 4, 5, 6, 7, 8, 9, 317]
    ground_truths = {317}

    assert recall_k(retrieved, ground_truths, 5) == 0.0
    assert recall_k(retrieved, ground_truths, 10) == 1.0
    assert reciprocal_rank_k(
        retrieved, ground_truths, 10
    ) == pytest.approx(0.1)
    assert ndcg_k(
        retrieved, ground_truths, 10
    ) == pytest.approx(0.28906483)
