"""Wide data in as many columns as there are training rows, with nothing lost for an L2 model.

A model with an L2 penalty fitted by its rows has weights in the row space of the
training matrix, so writing every row in an orthonormal basis of that space
gives the same decision values as the full matrix, in fewer numbers.
Use after a scaler that centres the columns. Fitted on the training rows only.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class RowSpace(BaseEstimator, TransformerMixin):
    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        if X.shape[1] <= X.shape[0]:
            self.train_, self.map_ = None, None
            return X
        values, vectors = np.linalg.eigh((X @ X.T).astype(np.float64))
        keep = values > values.max() * 1e-7
        scale = np.sqrt(values[keep])
        self.train_, self.map_ = X, (vectors[:, keep] / scale).astype(np.float32)
        return vectors[:, keep] * scale

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        return X if self.train_ is None else (X @ self.train_.T).astype(np.float64) @ self.map_
