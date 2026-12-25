from pathlib import Path
from time import perf_counter

import numpy as np

from src.data_loader import load_corpus
from src.sbert import SBERT
from src.cross_encoder import CrossRetriever
from src.adaptive import AdaptiveRetriever

class RetrievalService:

    def __init__(self, cache_dir="data/cache"):
        cache_dir = Path(cache_dir)

        self.corpus = load_corpus()

        embeddings = np.load(
            cache_dir / "minilm_corpus_embeddings.npy"
        )

        corpus_ids = np.load(
            cache_dir / "minilm_corpus_ids.npy"
        )

        self.sbert = SBERT(
            self.corpus,
            embeddings,
            corpus_ids
        )

        self.cross_encoder = CrossRetriever(self.sbert)

        self.adaptive = AdaptiveRetriever(
            self.sbert,
            self.cross_encoder,
            threshold=0.024967208664116978,
            feature="std_top10_score"
        )

        self.retrievers = {
            "sbert": self.sbert,
            "cross_encoder": self.cross_encoder,
            "adaptive": self.adaptive
        }

    def search(self, query, k=5, method="adaptive"):
        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if method not in self.retrievers:
            raise ValueError("Unknown retrieval method.")

        if not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50.")

        retriever = self.retrievers[method]

        start = perf_counter()

        candidates = retriever.retrieve(query, k=50)
        results = candidates.head(k)

        latency = (perf_counter() - start) * 1000

        reranked = (
            bool(candidates["reranked"].any())
            if "reranked" in candidates.columns
            else False
        )

        return {
            "query": query,
            "method": method,
            "latency_ms": latency,
            "reranked": reranked,
            "results": [
                {
                    "id": int(row["_id"]),
                    "text": row["text"],
                    "score": float(row["score"])
                }
                for _, row in results.iterrows()
            ]
        }