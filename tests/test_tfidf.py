
import pytest
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from src.tfidf import TFIDF


@pytest.fixture
def corpus():
    return pd.DataFrame({
        "_id": [101, 205, 308, 412, 517],
        "text": [
            "How to learn Python",
            "How to learn Java",
            "Python programming tutorial",
            "What is machine learning",
            "How to cook rice"
        ]
    })


@pytest.fixture
def retriever(corpus):
    return TFIDF(corpus)


def test_initialization(retriever, corpus):
    assert retriever.x.shape[0] == len(corpus)
    assert retriever.x.shape[1] == len(retriever.vectorizer.vocabulary_)


def test_exact_match(retriever):
    results = retriever.retrieve("How to learn Python", 3)

    assert results.iloc[0]["_id"] == 101
    assert results.iloc[0]["score"] == pytest.approx(1.0)


def test_number_of_results(retriever):
    results = retriever.retrieve("Python programming", 3)

    assert len(results) == 3


def test_descending_order(retriever):
    results = retriever.retrieve("How to learn Python", 4)

    scores = results["score"].to_numpy()

    assert np.all(scores[:-1] >= scores[1:])


def test_score_range(retriever):
    results = retriever.retrieve("Python programming", 4)

    assert np.all(results["score"] >= -1e-9)
    assert np.all(results["score"] <= 1.0 + 1e-9)


def test_unique_document_ids(retriever):
    results = retriever.retrieve("Python", 3)

    assert results["_id"].is_unique


def test_correct_document_mapping(retriever, corpus):
    results = retriever.retrieve("Python programming", 3)

    for _, row in results.iterrows():
        original = corpus.loc[corpus["_id"] == row["_id"]].iloc[0]

        assert row["text"] == original["text"]


def test_original_corpus_unchanged(retriever, corpus):
    original = corpus.copy(deep=True)

    retriever.retrieve("Python", 3)

    pd.testing.assert_frame_equal(corpus, original)


@pytest.mark.parametrize("k", [0, -1, None, 6])
def test_invalid_k(retriever, k):
    with pytest.raises(ValueError):
        retriever.retrieve("Python", k)


def test_out_of_vocabulary_query(retriever):
    results = retriever.retrieve("xyzabc", 3)

    assert len(results) == 3
    assert np.allclose(results["score"], 0.0)


def test_empty_query(retriever):
    results = retriever.retrieve("", 3)

    assert len(results) == 3
    assert np.allclose(results["score"], 0.0)


def test_cosine_similarity_equivalence(retriever):
    query = "How to learn Python"

    q = retriever.vectorizer.transform([query])
    expected = cosine_similarity(retriever.x, q).ravel()
    actual = (retriever.x @ q.T).toarray().ravel()

    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_top_k_correctness(retriever):
    query = "How to learn Python"
    k = 3

    q = retriever.vectorizer.transform([query])
    scores = cosine_similarity(retriever.x, q).ravel()

    expected_scores = np.sort(scores)[::-1][:k]
    actual_scores = retriever.retrieve(query, k)["score"].to_numpy()

    np.testing.assert_allclose(
        actual_scores, expected_scores, atol=1e-10
    )


def test_vectorizer_not_refitted(retriever):
    vocabulary_before = retriever.vectorizer.vocabulary_.copy()
    idf_before = retriever.vectorizer.idf_.copy()

    retriever.retrieve("Python", 2)
    retriever.retrieve("Java programming", 3)

    assert retriever.vectorizer.vocabulary_ == vocabulary_before
    np.testing.assert_array_equal(
        retriever.vectorizer.idf_, idf_before
    )


def test_custom_vectorizer(corpus):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    retriever = TFIDF(corpus, vectorizer=vectorizer)

    assert retriever.vectorizer is vectorizer
    assert "learn python" in retriever.vectorizer.vocabulary_
