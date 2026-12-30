"""Behavioural and adversarial tests for tools/agreement_study.py on made-up posts and labels."""

import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agreement_study as ag


@pytest.fixture(scope="module")
def world():
    test_ids = [f"ex_{i:06d}" for i in range(1000, 1765)]
    val_ids = [f"ex_{i:06d}" for i in range(100)]
    pool = [f"c{i}" for i in range(1107, 1401)]
    practice = {c: val_ids[i * 5:i * 5 + 5] for i, c in enumerate(ag.PRACTICE_CODES)}
    splits = pd.Series({**{r: "test" for r in test_ids}, **{r: "validation" for r in val_ids}})
    return ag.draw_sample(test_ids, pool, practice), splits


def make_export(sample, blocks=(1, 2, 3, 4, 5, 6), flip=0.1, seed=0):
    rng = np.random.default_rng(seed)
    counted = sample[sample["block"] > 0]
    truth = np.where(rng.random(len(counted)) < 0.27, "E", "N")
    people = {}
    for key in ("a1", "a2"):
        given = np.where(rng.random(len(counted)) < flip, np.where(truth == "E", "N", "E"), truth)
        keep = counted["block"].isin(blocks)
        people[key] = {"blocks": list(blocks), "labels": {i: [g, 0, 4000] for i, g, k in zip(counted["item"], given, keep) if k}}
    return {"annotators": people, "settled": {}}


def test_the_sample_is_even_reproducible_and_from_the_right_places(world):
    sample, splits = world
    ag.check_sample(sample, splits)
    counted = sample[sample["block"] > 0]
    assert counted.groupby("block")["source"].value_counts().unstack().to_numpy().tolist() == [[49, 51]] * 6
    assert (sample["source"] == "practice").sum() == 20


def test_the_committed_sample_passes_its_own_checks():
    sample = ag.read_sample()
    assert len(sample) == 620
    assert not set(sample.loc[sample["source"] == "pool", "candidate_id"]) & set(
        pd.read_csv(ag.POOL_LABELS_CSV, dtype=str)["candidate_id"])


@pytest.mark.parametrize("damage", ["training post", "repeat", "uneven", "practice from test"])
def test_a_sample_that_would_mislead_is_refused(world, damage):
    sample, splits = world[0].copy(), world[1].copy()
    first = sample.index[sample["source"] == "test"][0]
    if damage == "training post":
        splits[sample.loc[first, "row_id"]] = "train"
    elif damage == "repeat":
        sample.loc[first, "row_id"] = sample[sample["source"] == "test"]["row_id"].iloc[5]
    elif damage == "uneven":
        sample = sample.drop(index=first)
    else:
        sample.loc[0, "row_id"] = sample.loc[first, "row_id"]
    with pytest.raises(ag.AgreementError):
        ag.check_sample(sample, splits)


def test_the_page_never_carries_the_studys_label_of_a_counted_post(world):
    sample = world[0]
    ids = [*sample["row_id"][sample["row_id"] != ""], *sample["candidate_id"][sample["candidate_id"] != ""]]
    labels = pd.DataFrame({"row_id": [i for i in ids if i.startswith("ex_")]})
    labels["label_v2"], labels["basis"] = "EXTREMIST", "A2"
    data = ag.page_data(sample, {i: f"text of {i[-3:]} </script>" for i in ids}, labels, "## Extremist\n| A2 | states | \n")
    assert all(set(item) == {"id", "b", "s", "t"} for item in data["items"])
    page = ag.fill_template("<script>const D = /*DATA*/null;</script><!--RULES-->", data, "<p>rules</p>")
    assert page.count("</script>") == 1 and not re.search(r"ex_\d{6}|c1\d{3}\b", page)


def test_the_coefficients_match_known_values():
    from sklearn.metrics import cohen_kappa_score

    a = np.array(["E"] * 20 + ["E"] * 5 + ["N"] * 10 + ["N"] * 15)
    b = np.array(["E"] * 20 + ["N"] * 5 + ["E"] * 10 + ["N"] * 15)
    got = ag.coefficients(a, b, ("E", "N"))
    assert got["raw agreement"] == pytest.approx(0.70)
    assert got["Cohen's kappa"] == pytest.approx(0.40) == pytest.approx(cohen_kappa_score(a, b))
    assert got["PABAK"] == pytest.approx(0.40)
    # by hand: mean share of E is .55; AC1 chance = 2 * .55 * .45 = .495
    assert got["Gwet's AC1"] == pytest.approx((0.70 - 0.495) / (1 - 0.495))
    # by hand: 55 E and 45 N among 100 values; expected disagreement 2 * 55 * 45 / (100 * 99) = .5
    assert got["Krippendorff's alpha"] == pytest.approx(1 - 0.30 / 0.5)
    assert got["agreement on extremist"] == pytest.approx(40 / 55)
    assert (got["prevalence index"], got["bias index"]) == (pytest.approx(0.10), pytest.approx(0.10))


def test_perfect_and_chance_agreement():
    rng = np.random.default_rng(1)
    a, b = rng.choice(["E", "N"], 4000, p=[0.3, 0.7]), rng.choice(["E", "N"], 4000, p=[0.3, 0.7])
    assert ag.coefficients(a, a, ("E", "N"))["Cohen's kappa"] == pytest.approx(1)
    assert abs(ag.coefficients(a, b, ("E", "N"))["Cohen's kappa"]) < 0.05


def test_an_export_is_scored_on_the_blocks_both_submitted(world):
    sample = world[0]
    export = make_export(sample)
    export["annotators"]["a2"] = make_export(sample, blocks=(1, 2, 3))["annotators"]["a2"]
    labels = ag.read_export(export, sample)
    assert len(labels) == 300 and set(labels["block"]) == {1, 2, 3}


def test_the_whole_score_runs_and_leaves_out_unsettled_consensus(world):
    sample = world[0]
    export = make_export(sample)
    known = pd.DataFrame({"row_id": sample["row_id"][sample["source"] == "test"], "changed": "0"})
    known["label_v2"] = "NON_EXTREMIST"
    labels = ag.read_export(export, sample)
    table = ag.agreement_table(labels, known, draws=50)
    assert not table["comparison"].str.startswith("settled").any()
    primary = table[(table["comparison"] == "annotator 1 and annotator 2") & (table["posts"] == "all")].set_index("statistic")
    assert 0.4 < primary.loc["Cohen's kappa", "value"] < 0.75
    assert primary.loc["Cohen's kappa", "ci_low"] < primary.loc["Cohen's kappa", "value"] < primary.loc["Cohen's kappa", "ci_high"]
    export["settled"] = {i: {"final": "E", "code": "A2"} for i in labels.loc[labels["a1"] != labels["a2"], "item"]}
    again = ag.read_export(export, sample)
    assert (again["settled"] != "").all() and (again.loc[again["a1"] != again["a2"], "settled_code"] == "A2").all()
    assert ag.agreement_table(again, known, draws=50)["comparison"].str.startswith("settled").any()


@pytest.mark.parametrize("damage", ["one annotator", "third annotator", "gap", "stranger", "bad label", "too few", "bad final"])
def test_an_export_that_is_not_an_equal_double_labelling_is_refused(world, damage):
    sample = world[0]
    export = copy.deepcopy(make_export(sample))
    person = export["annotators"]["a1"]
    item = next(iter(person["labels"]))
    if damage == "one annotator":
        del export["annotators"]["a2"]
    elif damage == "third annotator":
        export["annotators"]["a3"] = person
    elif damage == "gap":
        del person["labels"][item]
    elif damage == "stranger":
        person["labels"]["w01"] = ["E", 0, 100]
    elif damage == "bad label":
        person["labels"][item] = ["X", 0, 100]
    elif damage == "too few":
        person["blocks"] = [1, 2]
    else:
        labels = ag.read_export(export, sample)
        export["settled"] = {labels.loc[labels["a1"] != labels["a2"], "item"].iloc[0]: {"final": "maybe"}}
    with pytest.raises(ag.AgreementError):
        ag.read_export(json.loads(json.dumps(export)), sample)
