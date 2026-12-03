"""NB-SVM features (Wang and Manning, 2012): n-gram indicators scaled by the naive-Bayes log-count ratio."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class LogCountRatio(BaseEstimator, TransformerMixin):
    """Scale each column of a non-negative sparse matrix by log(p / q).

    p and q are the smoothed, normalised column sums over the positive and the
    negative training rows. Fitted on the training rows of each fit only.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        y = np.asarray(y)
        p = self.alpha + np.asarray(X[y == 1].sum(axis=0)).ravel()
        q = self.alpha + np.asarray(X[y == 0].sum(axis=0)).ravel()
        self.ratio_ = np.log((p / p.sum()) / (q / q.sum()))
        return self

    def transform(self, X):
        return X.multiply(self.ratio_).tocsr()
