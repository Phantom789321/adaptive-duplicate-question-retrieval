import pytest
import api
from unittest.mock import Mock
from fastapi.testclient import TestClient
from contextlib import asynccontextmanager
import numpy as np

@pytest.fixture
def mock_service():
    service = Mock()

    service.corpus = [{"id": 1, "text": "What is Python?"}]
    service.retrievers = {"sbert": None, "cross_encoder": None, "adaptive": None}
    service.sbert.embeddings = np.array([[0]*10])

    service.search.return_value = {
        "query": "What is Python?",
        "method": "adaptive",
        "latency_ms": 10.0,
        "reranked": False,
        "results": [
            {"id": 1, "text": "What is Python?", "score": 0.95}
        ]
    }

    return service


@pytest.fixture
def client(monkeypatch, mock_service):
    monkeypatch.setattr(api, "RetrievalService", lambda: mock_service)

    with TestClient(api.app) as client:
        yield client

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_methods(client):
    response = client.get("/methods")

    assert response.status_code == 200
    assert set(response.json()["methods"]) == {"sbert", "cross_encoder", "adaptive"}

def test_search(client, mock_service):
    response = client.post("/search", json={"query": "What is Python?", "k": 5})

    assert response.status_code == 200
    assert response.json() == mock_service.search.return_value

    mock_service.search.assert_called_once_with(query="What is Python?", k=5, method="adaptive")

@pytest.mark.parametrize("query", [
    {"query": ""},
    {"query": "   "},
    {"query": "Python", "k": 0},
    {"query": "Python", "k": -1},
    {"query": "Python", "k": 51},
    {"query": "Python", "k": "invalid"},
    {"query": "Python", "method": "invalid"},
    {"k": 5},
    {},
    {"query": "a" * 1001},
    {"query": "Python", "k": 1.5}
])
def test_invalid_search(client, mock_service, query):
    response = client.post("/search", json=query)

    assert response.status_code == 422
    mock_service.search.assert_not_called()

@pytest.mark.parametrize("method", ["sbert","cross_encoder","adaptive"])
def test_default_parameters(client, mock_service, method):
    response = client.post("/search", json={"query": "What is Python?", "method": method})

    assert response.status_code == 200
    assert response.json() == mock_service.search.return_value

    mock_service.search.assert_called_once_with(query="What is Python?", k=5, method=method)

@pytest.mark.parametrize("k", [1, 25, 50])
def test_k(client, mock_service, k):
    response = client.post("/search", json={"query": "What is Python?", "k": k})
    
    assert response.status_code == 200
    assert response.json() == mock_service.search.return_value

    mock_service.search.assert_called_once_with(query="What is Python?", k=k, method="adaptive")

@pytest.mark.parametrize("text", [
    "\tWhat is Python?",
    "What is Python?\t",
    "\tWhat is Python?\t",
    "  What is Python?",
    "What is Python?  ",
    "  What is Python?  "
])
def test_whitespace_query(client, mock_service, text):
    response = client.post("/search", json={"query": text})
        
    assert response.status_code == 200
    assert response.json() == mock_service.search.return_value

    mock_service.search.assert_called_once_with(query="What is Python?", k=5, method="adaptive")

def test_stats(client, mock_service):
    response = client.get("/stats")

    assert response.status_code == 200
    assert response.json() == {
        "corpus_size": len(mock_service.corpus),
        "embedding_dimension": mock_service.sbert.embeddings.shape[1]
    }
