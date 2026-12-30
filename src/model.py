import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import cosine_similarity


class CosineGroupClassifier(ClassifierMixin, BaseEstimator):
    """One summed word-count vector per label; predict the most similar one."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack(
            [np.asarray(X[y == c].sum(axis=0)).ravel() for c in self.classes_]
        )
        return self

    def similarity(self, X):
        return cosine_similarity(X, self.centroids_)

    def predict(self, X):
        return self.classes_[self.similarity(X).argmax(axis=1)]
