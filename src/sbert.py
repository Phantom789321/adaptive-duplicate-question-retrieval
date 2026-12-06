from sentence_transformers import SentenceTransformer
import torch
import numpy as np
import pandas as pd


class SBERT():
    def __init__(self, corpus, embeddings, corpus_ids, model=None):
        # Validate corpus
        if corpus is None or corpus.empty:
            raise ValueError("Corpus cannot be empty.")

        if not {'_id', 'text'}.issubset(corpus.columns):
            raise ValueError("Corpus must contain '_id' and 'text' columns.")

        # Validate embedding matrix
        if not isinstance(embeddings, np.ndarray) or embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional NumPy array.")

        if len(corpus) != embeddings.shape[0]:
            raise ValueError("Number of embeddings must match corpus size.")

        # Validate corpus ID alignment
        if not np.array_equal(corpus['_id'].to_numpy(), corpus_ids):
            raise ValueError("Cached corpus IDs do not match corpus ordering.")

        # Initialize model
        self.model = model if model is not None else SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Validate embedding dimension
        expected_dim = self.model.get_embedding_dimension()

        if embeddings.shape[1] != expected_dim:
            raise ValueError(f"Expected embedding dimension {expected_dim}, but received {embeddings.shape[1]}.")
        
        self.corpus = corpus
        self.embeddings = embeddings
        self.corpus_ids = corpus_ids


    def retrieve(self, query, k):
        if not (k and 0 < k <= len(self.corpus)):
            raise ValueError("Invalid value for k.")

        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        scores = (self.embeddings @ q.T).ravel()

        indices = np.argpartition(scores, kth=-k, axis=None)[-k::]
        
        k_scores = scores[indices]
        sorted_indices = indices[np.argsort(k_scores)[::-1]]

        res = self.corpus.iloc[sorted_indices].copy()
        res['score'] = scores[sorted_indices]

        return res
