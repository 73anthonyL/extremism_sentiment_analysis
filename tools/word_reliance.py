"""WP11: does the word-reliance account hold on the test split?

The hypotheses, the word list and every rule below were fixed in
docs/preregistrations/WP11_word_reliance.md before this tool was run on a test
post, except `justified`, which was added after the results were read and is
marked post hoc there. Five commands, each writing one text-free table under
results_summary/rq/:

    python3 tools/word_reliance.py errors       # T1, T2: rq4_strong_word_errors.csv
    python3 tools/word_reliance.py credit       # T3:     rq2_strong_word_credit.csv
    python3 tools/word_reliance.py word-list    # T4:     rq1_word_list_classifier.csv
    python3 tools/word_reliance.py near-copies  # part 4: rq1_near_copies.csv
    python3 tools/word_reliance.py justified    # post hoc: rq4_strong_word_justified.csv
    python3 tools/word_reliance.py all

"Strong words" are the 31 words of WP11_strong_words.txt, chosen from training
posts. They are not a lexicon category: RQ2 to RQ4 keep their four categories.

errors       On the committed test probabilities at the locked thresholds: the
             false-positive rate on non-extremist posts with a strong word
             against those without (T1), and the miss rate on extremist posts
             without one against those with (T2). Fisher exact, two-sided, Holm
             over the comparison techniques, one family per test.
credit       On the per-post values of the committed whole-model test SHAP run
             (external/, verified against the committed word table): the mean
             credit of a strong word in non-extremist posts over its mean in
             extremist posts, over the words that occur in both, each weighted
             by the smaller of its two post counts. A word repeated in a post
             has its values summed.
word-list    Logistic regression on the presence of the 31 words and nothing
             else: fitted on train, threshold from validation, scored on test
             once. No attribution artifact, so it takes no part in RQ2 to RQ4.
near-copies  Each technique's test metrics on posts with and without a
             near-copy in train (word-set Jaccard >= 0.7).
justified    Post hoc. T1 and T2 hold for any imperfect model if posts with a
             strong word are extremist more often, so they do not show that a
             model leans on the words too much. This asks that: at equal model
             score, does a strong word still say anything about the label? The
             coefficient of "has a strong word" in a logistic regression of the
             label on the score's log-odds. Below 0 the model gives strong
             words more than the labels justify, above 0 less. The same is
             asked of the frozen identity lexicon, because RQ4's gap in
             false-positive rates has the same simpler explanation.

Intervals are percentile intervals over 2,000 bootstrap draws of near-copy
families (connected components at Jaccard >= 0.7 over the whole dataset), so
copies of one post never count as independent evidence.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics_core import compute_binary_metrics  # noqa: E402
from repo_paths import DOCS_DIR, RANDOM_SEED, RQ_DIR, SPLIT_ASSIGNMENTS_CSV  # noqa: E402

STRONG_WORDS_FILE = DOCS_DIR / "preregistrations" / "WP11_strong_words.txt"
N_STRONG_WORDS = 31
NEAR_COPY_JACCARD = 0.7
DEFAULT_DRAWS = 2000
CREDIT_BAR = 0.5
ALPHA = 0.05
OUTPUTS = {
    "errors": RQ_DIR / "rq4_strong_word_errors.csv",
    "credit": RQ_DIR / "rq2_strong_word_credit.csv",
    "justified": RQ_DIR / "rq4_strong_word_justified.csv",
    "word-list": RQ_DIR / "rq1_word_list_classifier.csv",
    "near-copies": RQ_DIR / "rq1_near_copies.csv",
}
WORD_RE = re.compile(r"\w+")
ROW_ID_RE = r"ex_\d{6}"
FORBIDDEN_COLUMNS = {"row_id", "text", "token", "text_hash", "message"}


class WordRelianceError(RuntimeError):
    """An input that would make the comparison wrong."""


def read_strong_words(path=STRONG_WORDS_FILE, expected=N_STRONG_WORDS):
    words = [w.strip() for w in Path(path).read_text().splitlines() if w.strip() and not w.startswith("#")]
    if len(set(words)) != len(words) or any(WORD_RE.fullmatch(w) is None or w != w.lower() for w in words):
        raise WordRelianceError(f"{path}: entries must be distinct single lower-case words")
    if len(words) != expected:
        raise WordRelianceError(f"{path}: {len(words)} words, the preregistered list has {expected}")
    return frozenset(words)


def word_set(text):
    return frozenset(WORD_RE.findall(str(text).lower()))


def near_copy_similarity(texts_a, texts_b):
    """Word-set Jaccard of every text in a against every text in b, as a dense array."""
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(analyzer=lambda t: sorted(word_set(t)), binary=True).fit([*texts_a, *texts_b])
    a = vectorizer.transform(texts_a).astype(np.float32)
    b = vectorizer.transform(texts_b).astype(np.float32)
    shared = np.asarray((a @ b.T).todense(), dtype=np.float32)
    size_a, size_b = np.asarray(a.sum(1)).ravel(), np.asarray(b.sum(1)).ravel()
    return shared / np.maximum(size_a[:, None] + size_b[None, :] - shared, 1)


def near_copy_families(texts, cut=NEAR_COPY_JACCARD, block=1000):
    """Connected components of the near-copy graph, one integer per text."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    texts, rows, cols = list(texts), [], []
    for start in range(0, len(texts), block):
        i, j = np.nonzero(near_copy_similarity(texts[start:start + block], texts) >= cut)
        rows.append(i + start)
        cols.append(j)
    i, j = np.concatenate(rows), np.concatenate(cols)
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(texts),) * 2))[1]


class Families:
    """Bootstrap draws of whole families over one fixed set of posts."""

    def __init__(self, family, draws=DEFAULT_DRAWS, seed=RANDOM_SEED):
        members = list(pd.Series(np.arange(len(family))).groupby(np.asarray(family)).indices.values())
        rng = np.random.default_rng(seed)
        self.n = len(family)
        self.draws = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
                      for _ in range(draws)]

    def interval(self, statistic):
        """(point, low, high): the statistic on all posts and its 95% percentile interval."""
        point = float(statistic(np.arange(self.n)))
        values = np.array([statistic(i) for i in self.draws], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 0.95 * len(self.draws):
            raise WordRelianceError("the statistic is undefined in more than 5% of the draws")
        low, high = np.percentile(values, [2.5, 97.5])
        return point, float(low), float(high)


def _mean(values):
    return values.mean() if len(values) else np.nan


# ------------------------------------------------------------------ T1 and T2
def error_rows(technique, y_true, flagged, strong, families):
    """T1 on the non-extremist posts and T2 on the extremist ones, for one technique."""
    from scipy.stats import fisher_exact

    y_true, flagged, strong = np.asarray(y_true), np.asarray(flagged, bool), np.asarray(strong, bool)
    rows = []
    for test, label, wrong, exposed, title in (
        ("T1", 0, flagged, strong, "false positives: with a strong word minus without"),
        ("T2", 1, ~flagged, ~strong, "misses: without a strong word minus with"),
    ):
        a, b = (y_true == label) & exposed, (y_true == label) & ~exposed
        if not a.any() or not b.any():
            raise WordRelianceError(f"{technique} {test}: one of the two groups is empty")
        table = [[int(wrong[a].sum()), int((~wrong[a]).sum())], [int(wrong[b].sum()), int((~wrong[b]).sum())]]
        point, low, high = families.interval(
            lambda i: _mean(wrong[i][a[i]].astype(float)) - _mean(wrong[i][b[i]].astype(float)))  # noqa: B023
        rows.append({
            "technique": technique, "test": test, "quantity": title,
            "n_exposed": int(a.sum()), "errors_exposed": table[0][0], "rate_exposed": wrong[a].mean(),
            "n_other": int(b.sum()), "errors_other": table[1][0], "rate_other": wrong[b].mean(),
            "difference": point, "ci_low": low, "ci_high": high, "fisher_p": float(fisher_exact(table)[1]),
        })
    return rows


def finish_errors(rows):
    from mcnemar_pairs import holm_adjust

    table = pd.DataFrame(rows).sort_values(["test", "technique"], kind="stable").reset_index(drop=True)
    table["fisher_p_holm"] = table.groupby("test")["fisher_p"].transform(lambda p: holm_adjust(p.to_numpy()))
    table["meets_criterion"] = (table["difference"] > 0) & (table["fisher_p_holm"] < ALPHA)
    return table


# ------------------------------------------------------------------------- T3
def credit_statistic(posts, labels, words):
    """The credit ratio as a function of a bootstrap draw (positions into `labels`).

    posts   list of (tokens, values), aligned with labels.
    """
    records = []
    for position, (tokens, values) in enumerate(posts):
        totals = {}
        for token, value in zip(tokens, values):
            word = token.strip().lower()
            if word in words:
                totals[word] = totals.get(word, 0.0) + float(value)
        records.extend((position, word, value) for word, value in totals.items())
    if not records:
        raise WordRelianceError("no explained post contains a strong word")
    where = np.array([r[0] for r in records])
    index = {w: i for i, w in enumerate(sorted({r[1] for r in records}))}
    word = np.array([index[r[1]] for r in records])
    value = np.array([r[2] for r in records])
    extremist = np.asarray(labels)[where] == 1

    def statistic(draw):
        times = np.bincount(draw, minlength=len(labels))[where].astype(float)
        count, total = {}, {}
        for key, mask in ((1, extremist), (0, ~extremist)):
            count[key] = np.bincount(word[mask], times[mask], len(index))
            total[key] = np.bincount(word[mask], (times * value)[mask], len(index))
        weight = np.minimum(count[0], count[1])
        ok = weight > 0
        if not ok.any():
            return np.nan
        harmless = (total[0][ok] / count[0][ok] * weight[ok]).sum()
        hostile = (total[1][ok] / count[1][ok] * weight[ok]).sum()
        return harmless / hostile if hostile > 0 else np.nan

    everything = np.bincount(word[extremist], minlength=len(index)), np.bincount(word[~extremist], minlength=len(index))
    statistic.words_in_both = int(((everything[0] > 0) & (everything[1] > 0)).sum())
    statistic.uses = {"extremist": int(extremist.sum()), "non_extremist": int((~extremist).sum())}
    return statistic


# --------------------------------------------------------------- near-copies
def near_copy_rows(technique, y_true, y_prob, threshold, copied, families):
    y_true, y_prob, copied = np.asarray(y_true), np.asarray(y_prob), np.asarray(copied, bool)
    flagged = y_prob >= threshold
    rows = []
    for posts, mask in (("all", np.ones(len(y_true), bool)), ("no near-copy in train", ~copied),
                        ("near-copy in train", copied)):
        metrics = compute_binary_metrics(y_true[mask], y_prob[mask], threshold)

        def accuracy(i, mask=mask):
            return _mean((flagged[i] == (y_true[i] == 1))[mask[i]].astype(float))

        def f1(i, mask=mask):
            t, f = (y_true[i] == 1)[mask[i]], flagged[i][mask[i]]
            found = 2 * (t & f).sum() + (~t & f).sum() + (t & ~f).sum()
            return 2 * (t & f).sum() / found if found else np.nan

        _, a_low, a_high = families.interval(accuracy)
        _, f_low, f_high = families.interval(f1)
        rows.append({
            "technique": technique, "posts": posts, "n": int(mask.sum()), "n_extremist": int((y_true[mask] == 1).sum()),
            "accuracy": metrics["accuracy"], "accuracy_ci_low": a_low, "accuracy_ci_high": a_high,
            "positive_f1": metrics["positive_f1"], "positive_f1_ci_low": f_low, "positive_f1_ci_high": f_high,
            "positive_recall": metrics["positive_recall"], "positive_precision": metrics["positive_precision"],
        })
    return rows


# ------------------------------------------------------------------- writing
def write_table(frame, path):
    """Refuse a table that carries text or a row, then write it."""
    bad = [c for c in frame.columns if str(c).lower() in FORBIDDEN_COLUMNS]
    if bad:
        raise WordRelianceError(f"refusing column(s) {bad}: the tables are text-free")
    for column in frame.columns:
        if frame[column].dtype == object and frame[column].astype(str).str.contains(ROW_ID_RE, regex=True).any():
            raise WordRelianceError(f"column {column} holds a row id; refusing to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.6g")
    return path


# ------------------------------------------------------------------ the study
def study_frame():
    """Every dataset row with its split, near-copy family and strong-word mark. Text stays in memory."""
    from split_protocol import build_processed_dataset

    splits = pd.read_csv(SPLIT_ASSIGNMENTS_CSV, usecols=["row_id", "split"], dtype=str)
    frame = build_processed_dataset()[["row_id", "text", "label"]].merge(
        splits, on="row_id", how="left", validate="one_to_one")
    if frame["split"].isna().any():
        raise WordRelianceError("a dataset row has no split")
    words = read_strong_words()
    frame["strong"] = [bool(word_set(t) & words) for t in frame["text"]]
    frame["family"] = near_copy_families(frame["text"])
    return frame


def comparison_techniques():
    from repo_paths import in_comparison
    from probs_artifact import available_techniques

    return [t for t in available_techniques("test") if in_comparison(t)]


def technique_test(technique, frame):
    """The committed test artifact joined to the study frame, refused on any label mismatch."""
    from identity_fpr import load_threshold
    from probs_artifact import load_technique_probs

    probs = load_technique_probs(technique, "test")
    merged = probs.merge(frame, on="row_id", how="left", validate="one_to_one", suffixes=("", "_data"))
    if merged["text"].isna().any() or (merged["split_data"] != "test").any() or (merged["y_true"] != merged["label"]).any():
        raise WordRelianceError(f"{technique}: the test artifact does not match the study's rows and labels")
    return merged, load_threshold(technique)


def run_errors(frame, draws):
    rows = []
    for technique in comparison_techniques():
        merged, threshold = technique_test(technique, frame)
        rows += error_rows(technique, merged["y_true"], merged["y_prob"] >= threshold, merged["strong"],
                           Families(merged["family"], draws))
    return finish_errors(rows)


def run_credit(frame, draws):
    from same_post_stability import load_whole_runs

    words, by_id, rows = read_strong_words(), frame.set_index("row_id"), []
    for technique, runs in sorted(load_whole_runs(assignments=frame[["row_id", "split"]]).items()):
        if "test" not in runs:
            raise WordRelianceError(f"{technique} has no whole-model test run")
        run_id, posts = runs["test"]
        meta = by_id.loc[list(posts)]
        statistic = credit_statistic(list(posts.values()), meta["label"].to_numpy(), words)
        point, low, high = Families(meta["family"], draws).interval(statistic)
        rows.append({
            "technique": technique, "run_id": run_id, "n_posts": len(posts), "words_in_both_classes": statistic.words_in_both,
            "uses_in_extremist": statistic.uses["extremist"], "uses_in_non_extremist": statistic.uses["non_extremist"],
            "credit_ratio": point, "ci_low": low, "ci_high": high, "meets_criterion": low > CREDIT_BAR,
        })
    return pd.DataFrame(rows)


def word_term(y_true, y_prob, strong):
    """Log-odds of the extremist label that a strong word adds at equal model score."""
    y, prob = np.asarray(y_true, float), np.clip(np.asarray(y_prob, float), 1e-4, 1 - 1e-4)
    x = np.column_stack([np.ones(len(y)), np.log(prob / (1 - prob)), np.asarray(strong, float)])
    beta = np.zeros(3)
    for _ in range(50):
        fitted = 1 / (1 + np.exp(-x @ beta))
        step = np.linalg.solve((x * (fitted * (1 - fitted))[:, None]).T @ x + 1e-9 * np.eye(3), x.T @ (y - fitted))
        beta += step
        if np.abs(step).max() < 1e-8:
            return float(beta[2])
    raise WordRelianceError("the fit did not converge")


def justified_row(technique, y_true, y_prob, strong, families):
    from sklearn.metrics import roc_auc_score

    y, prob, strong = np.asarray(y_true), np.asarray(y_prob, float), np.asarray(strong, bool)
    row = {"technique": technique}
    for name, group in (("with", strong), ("without", ~strong)):
        row |= {f"n_{name}": int(group.sum()), f"share_extremist_{name}": y[group].mean(),
                f"mean_score_{name}": prob[group].mean(), f"roc_auc_{name}": roc_auc_score(y[group], prob[group])}
    point, low, high = families.interval(lambda i: word_term(y[i], prob[i], strong[i]))
    reading = "too much weight" if high < 0 else "too little weight" if low > 0 else "no evidence of either"
    return row | {"word_term": point, "ci_low": low, "ci_high": high, "reading": reading}


def run_justified(frame, draws):
    from identity_fpr import identity_matches
    from lexicons import load_lexicons

    terms, rows = load_lexicons()["identity_term"], []
    text = frame.set_index("row_id")["text"]
    for technique in comparison_techniques():
        merged, _ = technique_test(technique, frame)
        families = Families(merged["family"], draws)
        groups = {"strong word": merged["strong"],
                  "identity term": [bool(m) for m in identity_matches(text.loc[merged["row_id"]].tolist(), terms)]}
        rows += [{"words": name, **justified_row(technique, merged["y_true"], merged["y_prob"], group, families)}
                 for name, group in groups.items()]
    return pd.DataFrame(rows).sort_values(["words", "technique"], ascending=[False, True])


def run_word_list(frame, draws):
    from notebook_kit import select_threshold
    from sklearn.linear_model import LogisticRegression

    words = sorted(read_strong_words())
    parts = {s: g.reset_index(drop=True) for s, g in frame.groupby("split")}
    x = {s: np.array([[w in present for w in words] for present in map(word_set, g["text"])], float)
         for s, g in parts.items()}
    model = LogisticRegression(C=1.0, max_iter=2000).fit(x["train"], parts["train"]["label"])
    prob = {s: model.predict_proba(x[s])[:, 1] for s in ("validation", "test")}
    threshold, _ = select_threshold(parts["validation"], prob["validation"])
    y = parts["test"]["label"].to_numpy()
    metrics = compute_binary_metrics(y, prob["test"], threshold)
    right = (prob["test"] >= threshold) == (y == 1)
    _, low, high = Families(parts["test"]["family"], draws).interval(lambda i: right[i].mean())
    keys = ("accuracy", "positive_f1", "positive_precision", "positive_recall", "roc_auc", "pr_auc")
    return pd.DataFrame([{"classifier": "logistic regression on the presence of the strong words", "n_words": len(words),
                          "threshold": threshold, "n_test": len(y), **{k: metrics[k] for k in keys if k in metrics},
                          "accuracy_ci_low": low, "accuracy_ci_high": high,
                          "share_of_extremist_posts_with_a_strong_word": parts["test"]["strong"][y == 1].mean(),
                          "share_of_non_extremist_posts_with_a_strong_word": parts["test"]["strong"][y == 0].mean()}])


def run_near_copies(frame, draws):
    train = frame.loc[frame["split"] == "train", "text"].tolist()
    test = frame[frame["split"] == "test"]
    copied = pd.Series(near_copy_similarity(test["text"].tolist(), train).max(1) >= NEAR_COPY_JACCARD, test["row_id"])
    rows = []
    for technique in comparison_techniques():
        merged, threshold = technique_test(technique, frame)
        rows += near_copy_rows(technique, merged["y_true"], merged["y_prob"], threshold,
                               copied.reindex(merged["row_id"]).to_numpy(), Families(merged["family"], draws))
    return pd.DataFrame(rows)


RUNNERS = {"errors": run_errors, "credit": run_credit, "justified": run_justified, "word-list": run_word_list,
           "near-copies": run_near_copies}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*RUNNERS, "all"])
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    args = parser.parse_args(argv)
    try:
        frame = study_frame()
        for name in RUNNERS if args.command == "all" else [args.command]:
            table = RUNNERS[name](frame, args.draws)
            print(f"wrote {write_table(table, OUTPUTS[name])}")
            print(table.drop(columns=[c for c in ("quantity", "run_id") if c in table]).round(3).to_string(index=False))
    except (WordRelianceError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
