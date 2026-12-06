

class AdaptiveRetriever():

    def __init__(self, retriever, reranker, threshold=0.05):
        self.retriever = retriever
        self.reranker = reranker
        self.threshold = threshold


    def should_rerank(self, candidates):
        scores = candidates['score']
        return (scores.iloc[0] - scores.iloc[4]) < self.threshold

    
    def retrieve(self, query, k=50):
        if k is None or k < 5:
            raise ValueError("Invalid k.")
        
        candidates = self.retriever.retrieve(query, k)
        
        if self.should_rerank(candidates):
            return self.reranker.rerank(query, candidates)
        
        return candidates