"""WP11: read the runs made for the word-reliance tests (amendment 1, Q, R1 and R2).

The rules are docs/preregistrations/WP11_word_reliance.md. Everything read here
is a per-post file under external/ (ids and numbers, no text); every table
written is text-free and holds no row id.

    python3 tools/word_reliance_runs.py full-credit   # T3 on all 262 test posts with a strong word
    python3 tools/word_reliance_runs.py questions     # Q: four questions added to technique 12, test split
    python3 tools/word_reliance_runs.py reward        # R1: training on reward instead of likelihood
    python3 tools/word_reliance_runs.py budget        # R2: how few words the decision needs
    python3 tools/word_reliance_runs.py dynabench     # test posts that are also in Dynabench, which one member of 11 was tuned on
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics_core import compute_binary_metrics  # noqa: E402
from repo_paths import EXTERNAL_DIR, RQ_DIR  # noqa: E402
from word_reliance import (  # noqa: E402
    CREDIT_BAR, DEFAULT_DRAWS, Families, WordRelianceError, credit_statistic, near_copy_similarity, read_strong_words,
    study_frame, technique_test, write_table,
)

WP11_DIR = EXTERNAL_DIR / "wp11" / "output"
EARLIER_DIR = EXTERNAL_DIR / "shap_swarm" / "output"           # the runs of 2026-12-23 on training posts
OUTPUTS = {
    "full-credit": RQ_DIR / "rq2_strong_word_credit_full.csv",
    "questions": RQ_DIR / "rq1_questions_added.csv",
    "reward": RQ_DIR / "rq3_reward_training.csv",
    "budget": RQ_DIR / "rq2_word_budget.csv",
    "dynabench": RQ_DIR / "rq1_dynabench_overlap.csv",
}
N_FOLDS = 5
N_QUESTION_COLUMNS = 16
BUDGETS = (1, 2, 3, 5)
CLOSE_ENOUGH = 0.03
MIN_CORRELATION = 0.95
QUESTION_BASE = "12_ROBERTA-BASE_FINE-TUNE"
# github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset (Vidgen et al. 2021), version 0.2.3
DYNABENCH_CSV = WP11_DIR.parent / "dynabench" / "v0.2.3.csv"
DYNABENCH_TECHNIQUES = ("07_TWITTER-ROBERTA_FINE-TUNE", "11_MULTI-CHECKPOINT_LOGIT-POOL", QUESTION_BASE)
DYNABENCH_OVERLAP, DYNABENCH_MIN_WORDS = 0.8, 5


# ------------------------------------------------------------------- reading
def read_folds(pattern, folder, frame, split="train"):
    """The five fold files as one table on the study's posts: each exactly once, labels as in the study."""
    paths = [Path(folder) / pattern.format(k) for k in range(N_FOLDS)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise WordRelianceError(f"missing {missing} in {folder}")
    table = pd.concat([pd.read_csv(p).assign(fold=k) for k, p in enumerate(paths)], ignore_index=True)
    posts = frame[frame["split"] == split].set_index("row_id")
    if table["row_id"].duplicated().any() or set(table["row_id"]) != set(posts.index):
        raise WordRelianceError(f"{pattern}: the folds do not hold every {split} post exactly once")
    posts = posts.loc[table["row_id"]]
    if (posts["label"].to_numpy() != table["label"].to_numpy()).any():
        raise WordRelianceError(f"{pattern}: labels differ from the study's")
    table["family"], table["strong"] = posts["family"].to_numpy(), posts["strong"].to_numpy()
    return table


def auc(y, score):
    """ROC-AUC with ties at one half; undefined without both classes."""
    from scipy.stats import rankdata

    positive = y == 1
    n1, n0 = positive.sum(), (~positive).sum()
    return (rankdata(score)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def auc_row(name, y, score, against, mask, families):
    """AUC of one score and its difference to another, on the masked posts, with intervals over families."""
    point, low, high = families.interval(lambda i: auc(y[i][mask[i]], score[i][mask[i]]))
    row = {"scorer": name, "n": int(mask.sum()), "roc_auc": point, "ci_low": low, "ci_high": high}
    if against is not None:
        d, d_low, d_high = families.interval(
            lambda i: auc(y[i][mask[i]], score[i][mask[i]]) - auc(y[i][mask[i]], against[i][mask[i]]))
        row |= {"difference": d, "difference_ci_low": d_low, "difference_ci_high": d_high}
    return row


# --------------------------------------------------------------- amendment 1
def join_parts(parts, expected):
    """{row_id: (tokens, values)} from the job's shares; every expected post once and no other."""
    table = pd.concat(parts, ignore_index=True)
    if table.duplicated(["row_id", "position"]).any():
        raise WordRelianceError("a post was explained twice")
    if set(table["row_id"]) != set(expected):
        raise WordRelianceError("the explained posts are not exactly the test posts with a strong word")
    table = table.sort_values(["row_id", "position"], kind="stable")
    return {r: (g["token"].astype(str).tolist(), g["attribution"].tolist()) for r, g in table.groupby("row_id")}


def shared_word_values(a, b, words):
    """The values both runs give the same strong word at the same place of the same post."""
    left, right = [], []
    for row_id in sorted(set(a) & set(b)):
        (tokens, x), (others, y) = a[row_id], b[row_id]
        if [t.strip() for t in tokens] != [t.strip() for t in others]:
            raise WordRelianceError("the two runs split a post into different words")
        for token, p, q in zip(tokens, x, y):
            if token.strip().lower() in words:
                left.append(p)
                right.append(q)
    return np.array(left), np.array(right)


def run_full_credit(frame, draws):
    from same_post_stability import load_whole_runs

    words = read_strong_words()
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    place = {r: i for i, r in enumerate(test["row_id"])}
    committed = load_whole_runs(assignments=frame[["row_id", "split"]])
    families, rows = Families(test["family"], draws), []
    techniques = sorted({p.name.split("__")[1] for p in WP11_DIR.glob("strong_posts__*__part*.csv")})
    if not techniques:
        raise WordRelianceError(f"no strong_posts files in {WP11_DIR}")
    for technique in techniques:
        parts = [pd.read_csv(p, keep_default_na=False) for p in sorted(WP11_DIR.glob(f"strong_posts__{technique}__part*.csv"))]
        posts = join_parts(parts, test.loc[test["strong"], "row_id"])
        old, new = shared_word_values(committed[technique]["test"][1], posts, words)
        correlation = float(np.corrcoef(old, new)[0, 1])
        if not correlation > MIN_CORRELATION:
            raise WordRelianceError(f"{technique}: the new values correlate {correlation:.3f} with the committed run, not above {MIN_CORRELATION}")
        aligned = [([], [])] * len(test)
        for row_id, post in posts.items():
            aligned[place[row_id]] = post
        statistic = credit_statistic(aligned, test["label"].to_numpy(), words)
        point, low, high = families.interval(statistic)
        rows.append({
            "technique": technique, "n_posts_explained": len(posts), "words_in_both_classes": statistic.words_in_both,
            "uses_in_extremist": statistic.uses["extremist"], "uses_in_non_extremist": statistic.uses["non_extremist"],
            "credit_ratio": point, "ci_low": low, "ci_high": high, "meets_criterion": low > CREDIT_BAR,
            "values_shared_with_committed_run": len(old), "correlation_with_committed_run": correlation,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- Q
def log_odds(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_combination(train, validation, test, y_train):
    """Standardised logistic regression (C = 1); probabilities for validation and test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(train, y_train)
    return model.predict_proba(validation)[:, 1], model.predict_proba(test)[:, 1]


def f1(y, flagged):
    hit = ((y == 1) & flagged).sum()
    total = (y == 1).sum() + flagged.sum()
    return 2 * hit / total if total else np.nan


def run_questions(frame, draws):
    from mcnemar_pairs import mcnemar_exact_p
    from notebook_kit import select_threshold
    from probs_artifact import load_technique_probs

    answers = pd.concat([pd.read_csv(p) for p in sorted((EARLIER_DIR / "questions").glob("answers__*.csv"))]
                        + [pd.read_csv(p) for p in sorted(WP11_DIR.glob("answers__*.csv"))])
    if answers["row_id"].duplicated().any():
        raise WordRelianceError("a post has two sets of answers")
    columns = [c for c in answers.columns if c not in ("row_id", "overall")]
    if len(columns) != N_QUESTION_COLUMNS:
        raise WordRelianceError(f"{len(columns)} answer columns, expected {N_QUESTION_COLUMNS}")
    answers = answers.set_index("row_id")[columns]
    train = read_folds("roberta__fold{}__probs.csv", EARLIER_DIR / "models", frame)
    val = load_technique_probs(QUESTION_BASE, "validation").assign(label=lambda f: f["y_true"])
    test, locked = technique_test(QUESTION_BASE, frame)
    y, base = test["y_true"].to_numpy(), test["y_prob"].to_numpy()

    def features(ids, p, use_base=True):
        got = answers.reindex(ids)
        if got.isna().any().any():
            raise WordRelianceError("a post has no answers")
        return np.column_stack([log_odds(p)] * use_base + [log_odds(got.to_numpy())])

    families, base_flag, rows = Families(test["family"], draws), base >= locked, []
    strong = test["strong"].to_numpy(bool)
    scored = {QUESTION_BASE: (base, locked)}
    for name, use_base in ((f"{QUESTION_BASE} + four questions", True), ("four questions alone", False)):
        p_val, p_test = fit_combination(features(train["row_id"], train["p"], use_base), features(val["row_id"], val["y_prob"], use_base),
                                        features(test["row_id"], base, use_base), train["label"].to_numpy())
        threshold, _ = select_threshold(val, p_val)
        scored[name] = (p_test, threshold)
    for name, (p, threshold) in scored.items():
        flagged = p >= threshold
        metrics = compute_binary_metrics(y, p, threshold)
        row = {"classifier": name, "threshold": threshold, "n_test": len(y), "accuracy": metrics["accuracy"],
               "positive_f1": metrics["positive_f1"], "roc_auc": auc(y, p),
               "false_positive_rate_with_strong_word": flagged[(y == 0) & strong].mean(),
               "false_positive_rate_without": flagged[(y == 0) & ~strong].mean(),
               "miss_rate_with_strong_word": (~flagged)[(y == 1) & strong].mean(),
               "miss_rate_without": (~flagged)[(y == 1) & ~strong].mean()}
        if name != QUESTION_BASE:
            for label, statistic in (
                ("f1_difference", lambda i, g=flagged: f1(y[i], g[i]) - f1(y[i], base_flag[i])),
                ("roc_auc_difference", lambda i, q=p: auc(y[i], q[i]) - auc(y[i], base[i])),
            ):
                row[label], row[f"{label}_ci_low"], row[f"{label}_ci_high"] = families.interval(statistic)
            right, base_right = flagged == (y == 1), base_flag == (y == 1)
            row["only_this_right"], row["only_base_right"] = int((right & ~base_right).sum()), int((base_right & ~right).sum())
            row["mcnemar_p"] = mcnemar_exact_p(row["only_this_right"], row["only_base_right"])
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ R1 and R2
def run_reward(frame, draws):
    table = read_folds("r1__fold{}.csv", WP11_DIR, frame)
    y, strong, families = table["label"].to_numpy(), table["strong"].to_numpy(bool), Families(table["family"], draws)
    control, rows = table["p__likelihood"].to_numpy(), []
    for arm in ("two-epochs", "likelihood", "reward", "reward-context"):
        score = table[f"p__{arm}"].to_numpy()
        for posts, mask in (("with a strong word", strong), ("all", np.ones(len(y), bool))):
            row = {"posts": posts, **auc_row(arm, y, score, None if arm == "likelihood" else control, mask, families)}
            row["mean_of_fold_aucs"] = np.mean([auc(y[mask & (table["fold"] == k)], score[mask & (table["fold"] == k)]) for k in range(N_FOLDS)])
            rows.append(row)
    for row in rows:
        row["helps"] = row["scorer"].startswith("reward") and row["posts"] == "with a strong word" and row["difference_ci_low"] > 0
    return pd.DataFrame(rows).sort_values("posts", kind="stable")


def run_budget(frame, draws):
    table = read_folds("r2__fold{}.csv", WP11_DIR, frame)
    y, families, everything = table["label"].to_numpy(), Families(table["family"], draws), np.ones(len(table), bool)
    for k in BUDGETS:                                      # three random choices averaged as AUCs, not as scores
        table[f"p__chance__{k}"] = table[f"p__chance0__{k}"]
    whole = table["p__whole"].to_numpy()
    rows = [{"chooser": "whole post", "words": "all", **auc_row("whole post", y, whole, None, everything, families)}]
    for chooser in ("policy", "shap", "fixed-weights", "chance"):
        for k in BUDGETS:
            row = {"chooser": chooser, "words": k,
                   **auc_row(chooser, y, table[f"p__{chooser}__{k}"].to_numpy(), whole, everything, families)}
            if chooser == "chance":
                row["mean_of_three_draws"] = np.mean([auc(y, table[f"p__chance{d}__{k}"].to_numpy()) for d in range(3)])
            row["within_bar_of_whole_post"] = row["difference"] >= -CLOSE_ENOUGH
            rows.append(row)
    out = pd.DataFrame(rows).drop(columns="scorer")
    out["shap_posts_shown_whole"] = np.where(out["chooser"] == "shap", int(table["shap_missing"].sum()), 0)
    return out


# ---------------------------------------------------------- Dynabench overlap
def in_other_corpus(texts, corpus, overlap=DYNABENCH_OVERLAP, min_words=DYNABENCH_MIN_WORDS, block=100):
    """Whether each text of at least `min_words` words shares `overlap` of its words with some corpus text."""
    texts, corpus = list(texts), list(corpus)
    best = np.concatenate([near_copy_similarity(texts[i:i + block], corpus).max(1) for i in range(0, len(texts), block)])
    return (best >= overlap) & np.array([len(t.split()) >= min_words for t in texts])


def run_dynabench(frame, draws):
    corpus = pd.read_csv(DYNABENCH_CSV, usecols=["text", "split"], dtype=str, keep_default_na=False)
    test = frame[frame["split"] == "test"]
    found = pd.DataFrame({name: in_other_corpus(test["text"], part["text"]) for name, part in
                          (("any split", corpus), ("its training split", corpus[corpus["split"] == "train"]))}, index=test["row_id"])
    rows = []
    for technique in DYNABENCH_TECHNIQUES:
        merged, threshold = technique_test(technique, frame)
        y, families = merged["y_true"].to_numpy(), Families(merged["family"], draws)
        flagged = (merged["y_prob"] >= threshold).to_numpy()
        for name in found:
            hit = found[name].reindex(merged["row_id"]).to_numpy(bool)
            for posts, mask in (("all", np.ones(len(y), bool)), ("not in Dynabench", ~hit), ("in Dynabench", hit)):
                accuracy = families.interval(lambda i, m=mask: (flagged[i] == (y[i] == 1))[m[i]].mean())
                score = families.interval(lambda i, m=mask: f1(y[i][m[i]], flagged[i][m[i]]))
                rows.append({"technique": technique, "dynabench_part": name, "posts": posts, "n": int(mask.sum()),
                             "n_extremist": int((y[mask] == 1).sum()),
                             **dict(zip(("accuracy", "accuracy_ci_low", "accuracy_ci_high"), accuracy)),
                             **dict(zip(("positive_f1", "positive_f1_ci_low", "positive_f1_ci_high"), score))})
    return pd.DataFrame(rows)


RUNNERS = {"full-credit": run_full_credit, "questions": run_questions, "reward": run_reward, "budget": run_budget,
           "dynabench": run_dynabench}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=list(RUNNERS))
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    args = parser.parse_args(argv)
    try:
        table = RUNNERS[args.command](study_frame(), args.draws)
        print(f"wrote {write_table(table, OUTPUTS[args.command])}")
        print(table.round(3).to_string(index=False))
    except (WordRelianceError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
