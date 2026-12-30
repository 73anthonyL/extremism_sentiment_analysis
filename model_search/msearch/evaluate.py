"""Scoring and comparison for the model search.

The core metrics come from the repository's `tools/metrics_core.py`
(`compute_binary_metrics`, `select_threshold`) so a number here means what it
means everywhere else in the repository. This module adds calibration error,
the identity-term false-positive rate, and the paired comparisons the
promotion rule uses.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from lexicons import load_lexicons, phrase_pattern  # noqa: E402
from metrics_core import compute_binary_metrics, select_threshold  # noqa: E402

THRESHOLD_GRID = tuple(round(float(x), 3) for x in np.linspace(0.05, 0.95, 181))
BOOTSTRAP_DRAWS = 5000
ECE_BINS = 10


def expected_calibration_error(y_true, y_prob, bins=ECE_BINS):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(y_prob, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            error += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(error)


def identity_mask(texts):
    """True for each text that contains an identity term from the repository's lexicon."""
    pattern = phrase_pattern(load_lexicons()["identity_term"])
    if pattern is None:
        return np.zeros(len(texts), dtype=bool)
    return np.array([bool(pattern.search(t)) for t in texts], dtype=bool)


def identity_fpr(y_true, y_pred, has_identity):
    """False-positive rate on non-extremist posts, with and without an identity term."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    negative = y_true == 0
    out = {}
    for name, mask in (("with_identity_terms", has_identity), ("without_identity_terms", ~has_identity)):
        rows = negative & mask
        out[f"n_negative_{name}"] = int(rows.sum())
        out[f"fpr_{name}"] = float(y_pred[rows].mean()) if rows.any() else float("nan")
    return out


def score(y_true, y_prob, threshold, has_identity=None):
    """All reported metrics for one set of probabilities at one threshold."""
    metrics = compute_binary_metrics(y_true, y_prob, threshold)
    metrics["ece"] = expected_calibration_error(y_true, y_prob)
    if has_identity is not None:
        y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
        metrics.update(identity_fpr(y_true, y_pred, has_identity))
    return metrics


def choose_threshold(y_true, y_prob):
    """The accuracy-maximising threshold on the shared grid (the repository's tie-breaks)."""
    threshold, _ = select_threshold(y_true, y_prob, THRESHOLD_GRID, metric="accuracy")
    return threshold


def correct(y_true, y_prob, threshold):
    return (np.asarray(y_prob, dtype=float) >= threshold).astype(int) == np.asarray(y_true).astype(int)


def paired_bootstrap(correct_a, correct_b, groups=None, draws=BOOTSTRAP_DRAWS, seed=0):
    """Accuracy of A minus accuracy of B on the same posts, resampled.

    Posts are resampled by near-duplicate group when `groups` is given, so a
    cluster of copies counts once. Returns the observed difference, a 95%
    interval, and the share of draws in which A is strictly ahead.
    """
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("the two models were not scored on the same posts")
    diff = a - b
    rng = np.random.default_rng(seed)
    if groups is None:
        unit_sum = diff
        unit_n = np.ones_like(diff)
    else:
        _, inverse = np.unique(np.asarray(groups), return_inverse=True)
        unit_sum = np.bincount(inverse, weights=diff)
        unit_n = np.bincount(inverse).astype(float)
    n_units = len(unit_sum)
    sampled = np.empty(draws)
    for start in range(0, draws, 250):  # in blocks, to keep the index matrix small
        picks = rng.integers(0, n_units, size=(min(250, draws - start), n_units))
        sampled[start:start + len(picks)] = unit_sum[picks].sum(axis=1) / unit_n[picks].sum(axis=1)
    return {
        "difference": float(diff.mean()),
        "ci95_low": float(np.percentile(sampled, 2.5)),
        "ci95_high": float(np.percentile(sampled, 97.5)),
        "p_a_ahead": float((sampled > 0).mean()),
        "draws": int(draws),
    }


def mcnemar(correct_a, correct_b):
    """Exact two-sided McNemar test on the discordant pairs."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    p_value = float(binomtest(only_a, n, 0.5).pvalue) if n else 1.0
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p_value}
