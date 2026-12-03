"""Frozen sentence-embedding encoders with an on-disk cache.

The encoder is never trained here and sees no label, so an embedding is a
fixed function of the text: caching it across folds leaks nothing. The cache
lives under external/ (it is keyed by a hash of the text and is not committed).
"""

import hashlib
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

CACHE_DIR = Path(__file__).resolve().parents[2] / "external" / "model_search" / "embedding_cache"
_MEMORY = {}


def _key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class FrozenEncoder(BaseEstimator, TransformerMixin):
    """Texts to L2-normalised sentence embeddings from a Hugging Face sentence encoder."""

    def __init__(self, model_id, prefix="", batch_size=32, max_seq_length=128):
        self.model_id = model_id
        self.prefix = prefix
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length

    def _cache_path(self):
        slug = f"{self.model_id}__{self.prefix}__{self.max_seq_length}".replace("/", "--").replace(" ", "_")
        return CACHE_DIR / f"{slug}.npz"

    def _load(self):
        path = self._cache_path()
        if path not in _MEMORY:
            _MEMORY[path] = {}
            if path.exists():
                with np.load(path, allow_pickle=False) as stored:
                    _MEMORY[path] = dict(zip(stored["keys"].astype(str).tolist(), stored["vectors"]))
        return _MEMORY[path]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = list(X)
        cache = self._load()
        keys = [_key(t) for t in texts]
        missing = sorted({t for t, k in zip(texts, keys) if k not in cache})
        if missing:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_id, device=_device())
            model.max_seq_length = self.max_seq_length
            vectors = model.encode([self.prefix + t for t in missing], batch_size=self.batch_size,
                                   normalize_embeddings=True, show_progress_bar=False)
            for text, vector in zip(missing, np.asarray(vectors, dtype=np.float32)):
                cache[_key(text)] = vector
            del model
            path = self._cache_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, keys=np.array(list(cache.keys())), vectors=np.stack(list(cache.values())))
        return np.stack([cache[k] for k in keys]).astype(np.float64)
