import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder


class CrossRetriever():

    def __init__(self, retriever, cross_model=None):
        self.retriever = retriever
        self.model = cross_model if cross_model is not None else CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")


    def rerank(self, query, candidates):
        candidates = candidates.rename(columns={'score': 'retrieval_score'})
        sentences = [[query, text] for text in candidates['text']]

        candidates['score'] = self.model.predict(sentences)
        return candidates.sort_values(by='score', ascending=False)
    
    
    def retrieve(self, query, k=50):
        retrieved = self.retriever.retrieve(query, k)
        return self.rerank(query, retrieved)
