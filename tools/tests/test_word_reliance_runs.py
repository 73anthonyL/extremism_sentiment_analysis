"""tools/word_reliance_runs.py must refuse runs that do not cover the right posts or do not match the committed run."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import word_reliance_runs as runs
from word_reliance import Families, WordRelianceError


def frame(n=40):
    return pd.DataFrame({"row_id": [f"r{i}" for i in range(n)], "split": "train", "label": [0, 1] * (n // 2),
                         "family": np.arange(n), "strong": [i % 3 == 0 for i in range(n)]})


def write_folds(folder, table):
    for k in range(runs.N_FOLDS):
        table.iloc[k::runs.N_FOLDS][["row_id", "label"]].assign(p=0.5).to_csv(folder / f"x__fold{k}.csv", index=False)


def test_folds_are_joined_to_the_study(tmp_path):
    write_folds(tmp_path, frame())
    table = runs.read_folds("x__fold{}.csv", tmp_path, frame())
    assert len(table) == 40 and (table["strong"] == (table["row_id"].str[1:].astype(int) % 3 == 0)).all()


@pytest.mark.parametrize("change, message", [
    (lambda t: t.iloc[1:], "exactly once"),
    (lambda t: pd.concat([t, t.iloc[:1]]), "exactly once"),
    (lambda t: t.assign(label=1 - t["label"]), "labels differ"),
])
def test_folds_with_wrong_posts_or_labels_are_refused(tmp_path, change, message):
    write_folds(tmp_path, change(frame()))
    with pytest.raises(WordRelianceError, match=message):
        runs.read_folds("x__fold{}.csv", tmp_path, frame())


def test_a_missing_fold_is_refused(tmp_path):
    write_folds(tmp_path, frame())
    (tmp_path / "x__fold3.csv").unlink()
    with pytest.raises(WordRelianceError, match="missing"):
        runs.read_folds("x__fold{}.csv", tmp_path, frame())


def test_auc_matches_scikit_learn_with_ties():
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 200), rng.integers(0, 9, 200) / 9
    assert runs.auc(y, score) == pytest.approx(roc_auc_score(y, score))
    assert np.isnan(runs.auc(np.ones(3), np.arange(3)))


def test_a_score_against_itself_differs_by_nothing():
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 80), rng.random(80)
    row = runs.auc_row("a", y, score, score, np.ones(80, bool), Families(np.arange(80), 100))
    assert row["difference"] == row["difference_ci_low"] == row["difference_ci_high"] == 0


def part(*posts):
    return pd.DataFrame([(r, i, t, v) for r, words in posts for i, (t, v) in enumerate(words)],
                        columns=["row_id", "position", "token", "attribution"])


def test_shares_must_hold_exactly_the_expected_posts():
    a, b = part(("r1", [("kill ", 0.4), ("them", 0.1)])), part(("r2", [("kill", 0.2)]))
    assert set(runs.join_parts([a, b], ["r1", "r2"])) == {"r1", "r2"}
    with pytest.raises(WordRelianceError, match="exactly"):
        runs.join_parts([a], ["r1", "r2"])
    with pytest.raises(WordRelianceError, match="exactly"):
        runs.join_parts([a, b], ["r1"])
    with pytest.raises(WordRelianceError, match="twice"):
        runs.join_parts([a, a], ["r1"])


def test_shared_values_need_the_same_words():
    old, new = {"r1": (["kill ", "them"], [0.4, 0.1])}, {"r1": (["kill", "them"], [0.5, 0.1]), "r2": (["kill"], [1.0])}
    left, right = runs.shared_word_values(old, new, {"kill"})
    assert left.tolist() == [0.4] and right.tolist() == [0.5]
    with pytest.raises(WordRelianceError, match="different words"):
        runs.shared_word_values(old, {"r1": (["kill them"], [0.5])}, {"kill"})


def test_the_outputs_are_not_the_committed_wp11_tables():
    from word_reliance import OUTPUTS
    assert not set(runs.OUTPUTS.values()) & set(OUTPUTS.values())


def test_a_match_in_another_corpus_needs_enough_shared_words():
    corpus = ["they want to take our country back now", "hello there"]
    texts = ["they want to take our country back", "they want to buy a red house", "hello there"]
    assert runs.in_other_corpus(texts, corpus).tolist() == [True, False, False]
