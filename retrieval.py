"""Retrievers for retrieval-augmented few-shot (kNN in-context learning).

The query and the pool items are represented as  [preceding question] + segment text.
Pool = training-fold units of the same side only (never the target's own fold).
"""
import numpy as np


def rep(u):
    q = u.get("context_q") or ""
    return (q + "\n" + u["text"]).strip()


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, pool):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.pool = pool
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, stop_words="english")
        self.X = self.vec.fit_transform([rep(u) for u in pool])

    def topk(self, u, k):
        q = self.vec.transform([rep(u)])
        sims = (self.X @ q.T).toarray().ravel()
        idx = np.argsort(-sims, kind="stable")[:k]
        return [self.pool[i] for i in idx]
