"""Several cached frozen feature sets side by side, as one float32 matrix. Never loads an encoder.

`FrozenEncoder` and `FrozenFeatures` compute what is missing from their cache,
which loads a model on this machine, and return float64. For a wide input
that is too much memory here (8 GB, shared). `FeatureBank` only reads the
caches those two write (filled on Kaggle by `kaggle_job.py features-push`),
keeps single precision, and refuses a post that is not cached instead of
computing it. A feature is still a fixed function of the text, from a model
that never saw a label of this dataset.
"""

import hashlib

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from components.embed import FrozenEncoder
from components.hf_features import FrozenFeatures

_BANKS = {}


def _key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source(spec):
    """A spec is ("encoder", model_id, prefix) or ("features", model_id, preprocess)."""
    kind, model_id, option = spec
    if kind == "encoder":
        return FrozenEncoder(model_id, prefix=option)
    if kind == "features":
        return FrozenFeatures(model_id, kind="pooled", preprocess=option)
    raise ValueError(f"unknown feature source {kind!r}")


class FeatureBank(BaseEstimator, TransformerMixin):
    def __init__(self, specs):
        self.specs = specs

    def _bank(self):
        ident = tuple(tuple(s) for s in self.specs)
        if ident not in _BANKS:
            index, blocks = None, []
            for spec in ident:
                path = _source(spec)._cache_path()
                if not path.exists():
                    raise RuntimeError(f"no feature cache for {spec[1]}: fetch it with `kaggle_job.py features-fetch`")
                with np.load(path, allow_pickle=False) as stored:
                    keys, vectors = stored["keys"].astype(str).tolist(), stored["vectors"].astype(np.float32)
                rows = dict(zip(keys, range(len(keys))))
                if index is None:
                    index = {k: i for i, k in enumerate(keys)}
                order = [None] * len(index)
                for k, i in index.items():
                    if k not in rows:
                        raise RuntimeError(f"the cache for {spec[1]} lacks posts that the first cache has")
                    order[i] = rows[k]
                blocks.append(vectors[np.asarray(order)])
            _BANKS.clear()  # one bank in memory at a time
            _BANKS[ident] = (index, np.hstack(blocks))
        return _BANKS[ident]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        index, matrix = self._bank()
        try:
            rows = np.asarray([index[_key(t)] for t in X])
        except KeyError:
            raise RuntimeError("a post is not in the feature caches; this component does not compute features") from None
        return matrix[rows]
