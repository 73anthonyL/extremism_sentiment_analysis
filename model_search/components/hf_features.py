"""Frozen features from any Hugging Face encoder or classifier checkpoint, with an on-disk cache.

Two feature kinds, both from a model that is never trained here and sees no
label of this dataset, so a feature is a fixed function of the text and
caching it across folds leaks nothing:

* `pooled`  the last layer's token states, averaged over the tokens of the post;
* `logits`  the outputs of a classifier checkpoint's own head (a model trained
            by others on another labelled dataset, used as a feature extractor).

The cache lives under external/ (keyed by a hash of the text; not committed).
"""

import hashlib
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

CACHE_DIR = Path(__file__).resolve().parents[2] / "external" / "model_search" / "feature_cache"
_MEMORY = {}


def _key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _cardiff(text):
    """The placeholders the cardiffnlp Twitter models were pretrained with."""
    return " ".join(
        "@user" if w.startswith("@") and len(w) > 1 else "http" if w.startswith("http") else w
        for w in text.split(" ")
    )


class FrozenFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, model_id, kind="pooled", preprocess="none", max_length=128, batch_size=32):
        self.model_id = model_id
        self.kind = kind
        self.preprocess = preprocess
        self.max_length = max_length
        self.batch_size = batch_size

    def _cache_path(self):
        slug = f"{self.model_id}__{self.kind}__{self.preprocess}__{self.max_length}".replace("/", "--")
        return CACHE_DIR / f"{slug}.npz"

    def _load(self):
        path = self._cache_path()
        if path not in _MEMORY:
            _MEMORY[path] = {}
            if path.exists():
                with np.load(path, allow_pickle=False) as stored:
                    _MEMORY[path] = dict(zip(stored["keys"].astype(str).tolist(), stored["vectors"]))
        return _MEMORY[path]

    def _compute(self, texts):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        if self.kind not in ("pooled", "logits"):
            raise ValueError(f"unknown feature kind {self.kind!r}")
        if self.preprocess not in ("none", "cardiff"):
            raise ValueError(f"unknown preprocess mode {self.preprocess!r}")
        device = _device()
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        loader = AutoModelForSequenceClassification if self.kind == "logits" else AutoModel
        model = loader.from_pretrained(self.model_id).to(device).eval()
        prepared = [_cardiff(t) if self.preprocess == "cardiff" else t for t in texts]
        order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]))
        out = [None] * len(prepared)
        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                rows = order[start:start + self.batch_size]
                batch = tokenizer([prepared[i] for i in rows], truncation=True, max_length=self.max_length,
                                  padding=True, return_tensors="pt").to(device)
                if self.kind == "logits":
                    vectors = model(**batch).logits.float()
                else:
                    states = model(**batch).last_hidden_state.float()
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    vectors = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                for i, vector in zip(rows, vectors.cpu().numpy().astype(np.float32)):
                    out[i] = vector
        del model
        return out

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = list(X)
        cache = self._load()
        keys = [_key(t) for t in texts]
        missing = sorted({t for t, k in zip(texts, keys) if k not in cache})
        if missing:
            for text, vector in zip(missing, self._compute(missing)):
                cache[_key(text)] = vector
            path = self._cache_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, keys=np.array(list(cache.keys())), vectors=np.stack(list(cache.values())))
        return np.stack([cache[k] for k in keys]).astype(np.float64)
