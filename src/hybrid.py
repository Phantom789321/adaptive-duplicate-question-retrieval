import pandas as pd
import numpy as np


class Hybrid():

    def __init__(self, tfidf, sbert, alpha=0.9, c=20):
        self.tfidf = tfidf
        self.sbert = sbert
        self.alpha = alpha
        self.c = c

    def retrieve(self, query, k=50):
        tfidf_candidates = self.tfidf.retrieve(query, k)
        sbert_candidates = self.sbert.retrieve(query, k)
        tfidf_candidates['rank'] = np.arange(1, k+1)
        sbert_candidates['rank'] = np.arange(1, k+1)

        merged = pd.merge(tfidf_candidates, sbert_candidates, on=['_id', 'text', 'title'], how='outer', suffixes=('_tfidf', '_sbert'))

        # Reciprocal Rank Fusion
        merged['score'] = ((1-self.alpha) / (self.c+merged['rank_tfidf'])).fillna(0) + ((self.alpha) / (self.c+merged['rank_sbert'])).fillna(0)

        return merged.nlargest(k, 'score')