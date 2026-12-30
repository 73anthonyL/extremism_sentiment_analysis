"""Behavioural and adversarial tests for tools/word_reliance.py on synthetic posts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import word_reliance as wr


def singles(n, draws=200):
    return wr.Families(np.arange(n), draws)


def test_the_preregistered_list_is_read_and_any_change_to_it_is_refused(tmp_path):
    words = wr.read_strong_words()
    assert len(words) == 31
    lines = [w for w in wr.STRONG_WORDS_FILE.read_text().splitlines() if not w.startswith("#")]
    (tmp_path / "short.txt").write_text("\n".join(lines[:-1]))
    (tmp_path / "twice.txt").write_text("\n".join(lines[:-1] + [lines[0]]))
    (tmp_path / "phrase.txt").write_text("\n".join(lines[:-1] + ["two words"]))
    for name in ("short.txt", "twice.txt", "phrase.txt"):
        with pytest.raises(wr.WordRelianceError):
            wr.read_strong_words(tmp_path / name)


def test_near_copies_are_chained_into_one_family_and_others_stay_apart():
    a = "one two three four five six seven eight nine ten"
    b = a.replace("ten", "eleven")          # 9 of 11 words shared with a
    c = b.replace("nine", "twelve")         # 9 of 11 shared with b, 8 of 12 with a: below the cut
    d = "nothing here is like the others at all"
    assert wr.near_copy_similarity([a], [c])[0, 0] < wr.NEAR_COPY_JACCARD
    family = wr.near_copy_families([a, d, c, b], block=2)
    assert family[0] == family[2] == family[3] != family[1]


def test_a_family_bootstrap_does_not_treat_copies_as_independent():
    values = np.array([1.0] * 50 + [0.0] * 50)
    apart = singles(100, 500).interval(lambda i: values[i].mean())
    copies = wr.Families(np.repeat(np.arange(4), 25), 500).interval(lambda i: values[i].mean())
    assert apart[0] == copies[0] == 0.5
    assert copies[2] - copies[1] > 3 * (apart[2] - apart[1])


def test_error_rows_count_the_right_posts_and_point_the_right_way():
    y = np.array([0] * 40 + [1] * 40)
    strong = np.tile([True, False], 40)
    flagged = strong.copy()                 # a classifier that is nothing but the word
    rows = wr.finish_errors(wr.error_rows("t", y, flagged, strong, singles(80)))
    t1, t2 = rows[rows.test == "T1"].iloc[0], rows[rows.test == "T2"].iloc[0]
    assert (t1.n_exposed, t1.errors_exposed, t1.errors_other, t1.difference) == (20, 20, 0, 1.0)
    assert (t2.n_exposed, t2.errors_exposed, t2.errors_other, t2.difference) == (20, 20, 0, 1.0)
    assert rows.meets_criterion.all()
    backwards = wr.finish_errors(wr.error_rows("t", y, ~strong, strong, singles(80)))
    assert (backwards.difference == -1.0).all() and not backwards.meets_criterion.any()


def test_a_significant_difference_in_one_technique_does_not_survive_holm_for_free():
    y, strong = np.repeat([0, 1], 60), np.tile([True, False], 60)
    rng = np.random.default_rng(0)
    rows = []
    for k in range(9):
        rows += wr.error_rows(f"t{k}", y, rng.random(120) < 0.3, strong, singles(120, 50))
    table = wr.finish_errors(rows)
    assert (table.fisher_p_holm >= table.fisher_p).all()
    for _, group in table.groupby("test"):
        assert group.fisher_p_holm.min() == pytest.approx(min(1.0, 9 * group.fisher_p.min()))


def test_an_empty_group_is_refused():
    with pytest.raises(wr.WordRelianceError):
        wr.error_rows("t", [0, 0, 1, 1], [True, False, True, False], [True] * 4, singles(4, 10))


def _posts(credit_harmless, credit_extremist, n=30):
    posts, labels = [], []
    for i in range(n):
        label = i % 2
        posts.append((["Kill ", "it "], np.array([credit_extremist if label else credit_harmless, 9.0])))
        labels.append(label)
    return posts, np.array(labels)


@pytest.mark.parametrize("harmless, expected", [(0.4, 1.0), (0.1, 0.25), (0.0, 0.0)])
def test_the_credit_ratio_is_the_words_own_credit_and_ignores_other_words(harmless, expected):
    posts, labels = _posts(harmless, 0.4)
    statistic = wr.credit_statistic(posts, labels, {"kill"})
    assert singles(30).interval(statistic)[0] == pytest.approx(expected)
    assert statistic.words_in_both == 1


def test_a_word_seen_in_one_class_only_cannot_move_the_ratio():
    posts, labels = _posts(0.2, 0.4)
    posts[1] = (["kill ", "white "], np.array([0.4, 5.0]))
    statistic = wr.credit_statistic(posts, labels, {"kill", "white"})
    assert statistic(np.arange(30)) == pytest.approx(0.5) and statistic.words_in_both == 1


def test_a_repeated_word_is_summed_within_its_post():
    posts = [(["kill ", "kill "], np.array([0.1, 0.1])), (["kill "], np.array([0.4]))]
    assert wr.credit_statistic(posts, np.array([0, 1]), {"kill"})(np.arange(2)) == pytest.approx(0.5)


def test_no_strong_word_at_all_is_refused():
    with pytest.raises(wr.WordRelianceError):
        wr.credit_statistic([(["hello "], np.array([0.1]))], np.array([1]), {"kill"})


def test_near_copy_rows_split_the_posts_and_keep_the_threshold():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0] * 5)
    prob = np.where(y == 1, 0.55, 0.1)
    copied = np.tile([True, True, False, False], 10)
    prob[(y == 1) & ~copied] = 0.45         # only the copies are caught at 0.5
    rows = pd.DataFrame(wr.near_copy_rows("t", y, prob, 0.5, copied, singles(40))).set_index("posts")
    assert rows.loc["near-copy in train", "positive_recall"] == 1.0
    assert rows.loc["no near-copy in train", "positive_recall"] == 0.0
    assert rows["n"].tolist() == [40, 20, 20]


@pytest.mark.parametrize("frame", [
    pd.DataFrame({"row_id": ["a"], "x": [1]}),
    pd.DataFrame({"note": ["see ex_000123"], "x": [1]}),
    pd.DataFrame({"Text": ["a post"], "x": [1]}),
])
def test_a_table_that_carries_a_row_or_text_is_not_written(frame, tmp_path):
    with pytest.raises(wr.WordRelianceError):
        wr.write_table(frame, tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()


@pytest.mark.parametrize("weight, reading", [(3.0, "too much weight"), (1.0, "no evidence of either"), (-1.0, "too little weight")])
def test_the_word_term_tells_too_much_weight_from_too_little(weight, reading):
    """The label depends on a strong word (log-odds 1) and on something else; a score that gives
    the word three times its due, or the wrong sign, must be told from one that gives it its due."""
    rng = np.random.default_rng(1)
    strong, other = rng.random(4000) < 0.4, rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(strong + other - 1)))).astype(int)
    prob = 1 / (1 + np.exp(-(weight * strong + other - 1)))
    row = wr.justified_row("made_up", y, prob, strong, singles(4000, 100))
    assert row["reading"] == reading
    assert row["share_extremist_strong_word"] > row["share_extremist_no_strong_word"]
