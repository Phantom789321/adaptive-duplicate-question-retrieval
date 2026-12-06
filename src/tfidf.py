import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TFIDF():

    def __init__(self, corpus, vectorizer=None):
        self.vectorizer = vectorizer if vectorizer else TfidfVectorizer(ngram_range=(1, 1),
         sublinear_tf=False, norm='l2', min_df=1, lowercase=True, stop_words=None)
        self.corpus = corpus
        self.x = self.vectorizer.fit_transform(corpus['text'])
    
    def retrieve(self, query, k=50):
        if not (k and 0 < k <= len(self.corpus)):
            raise ValueError("Invalid value for k.")

        q = self.vectorizer.transform([query])
        # scores = cosine_similarity(self.x, q).ravel()
        scores = (self.x @ q.T).toarray().ravel()
        indices = np.argpartition(scores, kth=-k, axis=None)[-k::]

        k_scores = scores[indices]
        sorted_indices = indices[np.argsort(k_scores)[::-1]]

        res = self.corpus.iloc[sorted_indices].copy()
        res['score'] = scores[sorted_indices]

        return res