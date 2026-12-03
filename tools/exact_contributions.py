#!/usr/bin/env python3
"""Ground truth for the SHAP pipeline: a linear model's exact word contributions.

For a logistic regression over word TF-IDF, what every feature adds to a
post's log-odds is known exactly: its coefficient times its TF-IDF value in
that post. A unigram's contribution belongs to its word. An n-gram's is split
equally among its words, which is its Shapley share, since the feature is
present only when all of them are. This tool compares a committed SHAP run
with those contributions post by post, using the per-post attribution file
and the saved pipeline under external/.

It is a diagnostic beside `tools/validate_shap.py`, not a pass rule. The
coefficient check ranks words across posts by one number per word, so its
Spearman falls when a model gives many words near-zero weights, whatever the
explainer does. This check asks the explainer's own question instead: within
a post, does SHAP order the words the way the model's arithmetic does? It
also splits the coefficient check's statistic by coefficient size, which
shows whether a low value comes from the words the model uses or from the
ones it barely uses.

SHAP explains the probability and the contributions are log-odds. Within a
post the two differ by a monotone map, so ranks are compared within posts;
the word-level figures, which average over posts, are reported for context.

Reads
    results_summary/<T>/attributions/<run_id>.csv, .json  the committed run
    results_summary/<T>/attributions/coefficients.csv     word, coefficient
    external/<T>/attributions_local/<run_id>.csv          row_id, position, token, attribution
    external/<T>/weights/pipeline.joblib                  TF-IDF vectorizer + linear classifier
    data/dataset.csv, data/labels/, splits/               the posts of the run's split

Refuses a per-post file that does not rebuild the committed word table, a
post that is not in the run's split, and a pipeline that is not a word-level
TF-IDF vectorizer followed by one linear classifier.

Writes <run_id>__exact_contribution_check.json: counts and correlations only.
No text, row id or hash leaves memory.

USAGE
-----
    python3 tools/exact_contributions.py --technique 01_LOG-REG_TF-IDF
    python3 tools/exact_contributions.py --technique 01_LOG-REG_TF-IDF --run-id shap-partition_test_seed30
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import notebook_kit as nk  # noqa: E402
from attributions import (  # noqa: E402
    AttributionArtifactError,
    attributions_dir,
    attributions_path,
    list_runs,
    read_meta,
)
from repo_paths import REPO_ROOT, SPLIT_ASSIGNMENTS_CSV  # noqa: E402
from split_beeswarms import SplitBeeswarmsError, read_posts, table_difference  # noqa: E402
from validate_shap import load_coefficients  # noqa: E402

ANCHOR_TECHNIQUE = "01_LOG-REG_TF-IDF"
EXTERNAL_ROOT = REPO_ROOT / "external"
LOCAL_SUBDIR = "attributions_local"
COEFFICIENTS_FILENAME = "coefficients.csv"
CHECK_SUFFIX = "__exact_contribution_check.json"
# A rank correlation over fewer words than this says little about one post.
MIN_WORDS_PER_POST = 5
TABLE_TOLERANCE = 1e-6


class ExactContributionError(RuntimeError):
    """The inputs do not allow an exact-contribution check."""


def linear_parts(pipeline, label="pipeline"):
    """(vectorizer, coefficients, feature names) of a word TF-IDF + linear pipeline, or refuse."""
    steps = [step for _, step in getattr(pipeline, "steps", [])]
    vectorizers = [s for s in steps if hasattr(s, "vocabulary_")]
    linear = [s for s in steps if hasattr(s, "coef_")]
    if len(steps) != 2 or len(vectorizers) != 1 or len(linear) != 1:
        raise ExactContributionError(
            f"{label}: expected a vectorizer followed by one linear classifier, found "
            f"{[type(s).__name__ for s in steps]}"
        )
    vectorizer, classifier = vectorizers[0], linear[0]
    if getattr(vectorizer, "analyzer", None) != "word":
        raise ExactContributionError(
            f"{label}: the vectorizer's analyzer is {getattr(vectorizer, 'analyzer', None)!r}; only "
            "word-level features have an exact word contribution"
        )
    coefficients = np.asarray(classifier.coef_, dtype=float)
    names = np.asarray(vectorizer.get_feature_names_out())
    if coefficients.ndim != 2 or coefficients.shape[0] != 1 or coefficients.shape[1] != len(names):
        raise ExactContributionError(
            f"{label}: coefficients of shape {coefficients.shape} do not give one weight per feature "
            f"({len(names)} features)"
        )
    return vectorizer, coefficients.ravel(), names


def exact_contributions(vectorizer, coefficients, names, texts):
    """One dict per text: word -> its exact contribution to the log-odds."""
    matrix = vectorizer.transform([str(t) for t in texts]).tocsr()
    parts_of = [name.split(" ") for name in names]
    posts = []
    for i in range(matrix.shape[0]):
        row = matrix.getrow(i)
        per_word = {}
        for j, value in zip(row.indices, row.data):
            parts = parts_of[j]
            share = coefficients[j] * value / len(parts)
            for word in parts:
                per_word[word] = per_word.get(word, 0.0) + share
        posts.append(per_word)
    return posts


def shap_by_word(tokens, values):
    """word -> summed attribution in one post, by the kit's own rule."""
    frame = nk.aggregate_word_attributions([tokens], [values])
    return dict(zip(frame["word"], frame["mean_attribution"]))


def _spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return float(spearmanr(a, b).correlation)


def _rounded(value, digits=4):
    return None if value is None else round(float(value), digits)


def compare(posts, exact, coefficients_frame):
    """Statistics of SHAP against exact contributions. `posts` and `exact` are aligned lists."""
    within, pairs = [], []
    shap_only = 0
    for (_, tokens, values), exact_words in zip(posts, exact):
        shap_words = shap_by_word(tokens, values)
        shared = sorted(set(shap_words) & set(exact_words))
        shap_only += len(set(shap_words) - set(exact_words))
        pairs += [(w, shap_words[w], exact_words[w]) for w in shared]
        if len(shared) >= MIN_WORDS_PER_POST:
            rho = _spearman([shap_words[w] for w in shared], [exact_words[w] for w in shared])
            if rho is not None:
                within.append(rho)
    if not pairs or not within:
        raise ExactContributionError("no post has enough words in the model's vocabulary to compare")

    frame = pd.DataFrame(pairs, columns=["word", "shap", "exact"])
    nonzero = frame[frame["exact"] != 0.0]
    words = frame.groupby("word").agg(shap=("shap", "mean"), exact=("exact", "mean"), support=("shap", "size"))
    words = words.join(coefficients_frame.set_index("word")["coefficient"], how="inner")
    if words.empty:
        raise ExactContributionError("no explained word has a coefficient in coefficients.csv")
    cut = float(words["coefficient"].abs().median())
    halves = {}
    for name, part in (("top_half", words[words["coefficient"].abs() >= cut]),
                       ("bottom_half", words[words["coefficient"].abs() < cut])):
        halves[name] = {
            "n_words": int(len(part)),
            "spearman_shap_vs_coefficient": _rounded(_spearman(part["shap"], part["coefficient"])),
            "sign_agreement": _rounded(
                (np.sign(part["shap"]) == np.sign(part["coefficient"])).mean() if len(part) else None
            ),
        }
    within = np.asarray(within)
    return {
        "n_posts": len(posts),
        "n_posts_scored": int(len(within)),
        "min_words_per_post": MIN_WORDS_PER_POST,
        "n_post_word_pairs": int(len(frame)),
        "n_post_words_outside_the_model_vocabulary": int(shap_only),
        "within_post_spearman": {
            "median": _rounded(np.median(within)),
            "q25": _rounded(np.quantile(within, 0.25)),
            "q75": _rounded(np.quantile(within, 0.75)),
            "share_of_posts_at_least_0_8": _rounded((within >= 0.8).mean()),
        },
        "post_word_sign_agreement": _rounded(
            (np.sign(nonzero["shap"]) == np.sign(nonzero["exact"])).mean() if len(nonzero) else None
        ),
        "word_level": {
            "n_words": int(len(words)),
            "spearman_shap_vs_exact": _rounded(_spearman(words["shap"], words["exact"])),
            "spearman_exact_vs_coefficient": _rounded(_spearman(words["exact"], words["coefficient"])),
            "spearman_shap_vs_coefficient": _rounded(_spearman(words["shap"], words["coefficient"])),
        },
        "coefficient_check_by_weight": {"median_abs_coefficient": _rounded(cut), **halves},
    }


def load_pipeline(technique, external_root=EXTERNAL_ROOT):
    import joblib

    path = Path(external_root) / technique / "weights" / "pipeline.joblib"
    if not path.is_file():
        raise ExactContributionError(
            f"{technique}: no saved pipeline at {path}; restore it with tools/run_manifest.py fetch --predictor"
        )
    return joblib.load(path)


def study_frames():
    """The study dataset and the committed split assignment."""
    from split_protocol import build_processed_dataset

    assignments = pd.read_csv(SPLIT_ASSIGNMENTS_CSV, dtype=str)[["row_id", "split"]]
    return build_processed_dataset()[["row_id", "text"]], assignments


def check(technique, run_id, results_dir=None, external_root=EXTERNAL_ROOT, processed=None,
          assignments=None, pipeline=None):
    """Compare one whole-model run with the model's exact contributions; return the statistics."""
    label = f"{technique}/{run_id}"
    try:
        meta = read_meta(technique, run_id, results_dir)
    except AttributionArtifactError as error:
        raise ExactContributionError(str(error)) from error
    if meta.get("member") is not None:
        raise ExactContributionError(f"{label}: a member run has no saved pipeline of its own")
    split = meta["split"]
    committed_path = attributions_path(technique, run_id, results_dir)
    coefficients_path = attributions_dir(technique, results_dir) / COEFFICIENTS_FILENAME
    if not coefficients_path.is_file():
        raise ExactContributionError(f"{label}: no {COEFFICIENTS_FILENAME}; the check needs a linear model")
    try:
        posts = read_posts(Path(external_root) / technique / LOCAL_SUBDIR / f"{run_id}.csv", label)
        difference = table_difference(posts, pd.read_csv(committed_path, keep_default_na=False), label)
    except SplitBeeswarmsError as error:
        raise ExactContributionError(str(error)) from error
    if difference > TABLE_TOLERANCE:
        raise ExactContributionError(
            f"{label}: the per-post file does not reproduce the committed word table "
            f"(max |diff| {difference:.2g}, tolerance {TABLE_TOLERANCE:g})"
        )
    if processed is None or assignments is None:
        processed, assignments = study_frames()
    in_split = set(assignments.loc[assignments["split"] == split, "row_id"].astype(str))
    outside = [row_id for row_id, _, _ in posts if str(row_id) not in in_split]
    if outside:
        raise ExactContributionError(
            f"{label}: {len(outside)} explained post(s) are not in the {split} split"
        )
    text_of = dict(zip(processed["row_id"].astype(str), processed["text"]))
    vectorizer, coefficients, names = linear_parts(
        load_pipeline(technique, external_root) if pipeline is None else pipeline, label
    )
    exact = exact_contributions(vectorizer, coefficients, names, [text_of[str(p[0])] for p in posts])
    ngram = np.array([" " in name for name in names])
    stats = {
        "technique": technique,
        "run_id": run_id,
        "split": split,
        "explainer": meta.get("explainer"),
        "rule": "diagnostic; the pass rule is the coefficient check of tools/validate_shap.py",
        **compare(posts, exact, load_coefficients(coefficients_path)),
        "model": {
            "n_features": int(len(names)),
            "n_ngram_features": int(ngram.sum()),
            "share_of_absolute_weight_on_ngrams": _rounded(
                np.abs(coefficients[ngram]).sum() / np.abs(coefficients).sum()
            ),
        },
        "per_post_file_vs_committed_table_max_abs_diff": float(f"{difference:.3g}"),
    }
    return stats


def write_check(technique, run_id, stats, results_dir=None):
    path = attributions_dir(technique, results_dir) / f"{run_id}{CHECK_SUFFIX}"
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return path


def whole_model_runs(technique, results_dir=None):
    return [run for run in list_runs(technique, results_dir)
            if read_meta(technique, run, results_dir).get("member") is None]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--technique", default=ANCHOR_TECHNIQUE)
    parser.add_argument("--run-id", default=None, help="default: every whole-model run of the technique")
    args = parser.parse_args()
    try:
        runs = [args.run_id] if args.run_id else whole_model_runs(args.technique)
        if not runs:
            raise ExactContributionError(f"{args.technique}: no whole-model attribution run")
        processed, assignments = study_frames()
        pipeline = load_pipeline(args.technique)
        for run_id in runs:
            stats = check(args.technique, run_id, processed=processed, assignments=assignments, pipeline=pipeline)
            path = write_check(args.technique, run_id, stats)
            within, words = stats["within_post_spearman"], stats["word_level"]
            halves = stats["coefficient_check_by_weight"]
            print(f"wrote {path}")
            print(f"  posts scored             {stats['n_posts_scored']} of {stats['n_posts']}")
            print(f"  within-post Spearman     median {within['median']:.3f} "
                  f"(quartiles {within['q25']:.3f} to {within['q75']:.3f})")
            print(f"  sign agreement           {stats['post_word_sign_agreement']:.3f} over post-word pairs")
            print(f"  word level               SHAP vs exact {words['spearman_shap_vs_exact']:.3f}, "
                  f"exact vs coefficient {words['spearman_exact_vs_coefficient']:.3f}")
            print(f"  coefficient check split  top half {halves['top_half']['spearman_shap_vs_coefficient']:.3f}, "
                  f"bottom half {halves['bottom_half']['spearman_shap_vs_coefficient']:.3f} by |coefficient|")
    except (ExactContributionError, AttributionArtifactError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
