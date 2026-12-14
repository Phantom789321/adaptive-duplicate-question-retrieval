import numpy as np


class AdaptiveRetriever():

    def __init__(self, retriever, reranker, threshold=0.05, feature='top5_margin'):
        self.retriever = retriever
        self.reranker = reranker
        self.threshold = threshold
        self.feature = feature


    def calculate_confidence(self, candidates):
        scores = candidates["score"].to_numpy(dtype=np.float64)

        if self.feature == "top_score":
            return scores[0]

        if self.feature == "score_margin":
            return scores[0] - scores[1]

        if self.feature == "top5_margin":
            return scores[0] - scores[4]

        if self.feature == "mean_top5_score":
            return np.mean(scores[:5])

        if self.feature == "mean_top10_score":
            return np.mean(scores[:10])

        if self.feature == "std_top5_score":
            return np.std(scores[:5])

        if self.feature == "std_top10_score":
            return np.std(scores[:10])


    def should_rerank(self, candidates):
        confidence = self.calculate_confidence(candidates)
        return confidence < self.threshold

    
    def retrieve(self, query, k=50):
        if k is None or k < 5:
            raise ValueError("Invalid k.")
        
        candidates = self.retriever.retrieve(query, k)
        
        reranked = self.should_rerank(candidates)

        if reranked:
            candidates = self.reranker.rerank(query, candidates)

        candidates["reranked"] = reranked

        return candidates