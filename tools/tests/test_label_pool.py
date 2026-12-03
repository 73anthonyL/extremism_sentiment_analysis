"""Behavioural and adversarial tests for tools/label_pool.py on synthetic text."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

from label_pool import (
    ADJUDICATOR,
    LabelPoolError,
    ingest,
    normalise_text,
    pool_id_of,
    read_exports,
    select_pool,
    verify_pool,
    write_pool,
)

VOCAB = [f"{a}{b}{c}" for a in "bdfglmnprst" for b in "aeiou" for c in "kmnrstx"]


def _sentence(rng, n_words):
    return " ".join(rng.choice(VOCAB, size=n_words))


@pytest.fixture
def corpus(tmp_path):
    """A synthetic source of 3000 distinct posts and a dataset drawn from it."""
    rng = np.random.default_rng(7)
    texts = []
    while len(texts) < 3000:
        text = _sentence(rng, int(rng.integers(4, 30)))
        if text not in texts:
            texts.append(text)
    source = pd.DataFrame({"Content": texts,
                           "Label": rng.integers(0, 2, size=len(texts)).astype(str)})
    source_csv = tmp_path / "source.csv"
    source.to_csv(source_csv, index=False)
    picked = rng.choice(len(texts), size=300, replace=False)
    dataset = pd.DataFrame({
        "Original_Message": [texts[i] for i in picked],
        "Extremism_Label": rng.choice(["EXTREMIST", "NON_EXTREMIST"], size=300),
    })
    dataset_csv = tmp_path / "dataset.csv"
    dataset.to_csv(dataset_csv, index=False)
    return source_csv, dataset_csv, source, dataset


@pytest.fixture
def pool_dir(corpus, tmp_path):
    source_csv, dataset_csv, _, _ = corpus
    pool, manifest = select_pool(source_csv, dataset_csv, size=200, target=150)
    return write_pool(pool, manifest, tmp_path / "pool")


def _export(path, pool_dir, annotator, labels, pool_id=None):
    pool = pd.read_csv(pool_dir / "pool.csv", dtype=str, keep_default_na=False)
    rows = pd.DataFrame({
        "candidate_id": list(labels),
        "annotator": annotator,
        "label": list(labels.values()),
        "flag": "",
        "pool_id": pool_id or pool_id_of(pool),
    })
    rows.to_csv(path, index=False)
    return path


class TestSelect:
    def test_pool_is_disjoint_from_the_dataset_and_in_its_text_form(self, corpus):
        source_csv, dataset_csv, _, dataset = corpus
        pool, manifest = select_pool(source_csv, dataset_csv, size=200, target=150)
        assert len(pool) == 200 == manifest["size"]
        assert not set(pool["text"]) & set(dataset["Original_Message"])
        assert pool["text"].is_unique
        assert (pool["text"].map(normalise_text) == pool["text"]).all()

    def test_strata_meet_their_targets(self, corpus):
        source_csv, dataset_csv, _, _ = corpus
        _, manifest = select_pool(source_csv, dataset_csv, size=200, target=150)
        for cell in manifest["strata"].values():
            assert cell["drawn"] == cell["target"]
        assert sum(c["target"] for c in manifest["strata"].values()) == 200

    def test_same_seed_draws_the_same_pool(self, corpus):
        source_csv, dataset_csv, _, _ = corpus
        first, a = select_pool(source_csv, dataset_csv, size=120, target=100)
        second, b = select_pool(source_csv, dataset_csv, size=120, target=100)
        assert a["pool_id"] == b["pool_id"]
        assert first["text"].tolist() == second["text"].tolist()

    def test_frame_end_limits_the_source_rows(self, corpus):
        source_csv, dataset_csv, _, _ = corpus
        pool, _ = select_pool(source_csv, dataset_csv, size=100, target=80, frame_end=1500)
        assert pool["source_row"].max() < 1500

    def test_near_copies_of_dataset_rows_stay_out(self, corpus):
        source_csv, dataset_csv, source, dataset = corpus
        copies = [f"{text} zzq" for text in dataset["Original_Message"][:60]]
        grown = pd.concat([source, pd.DataFrame({"Content": copies, "Label": "1"})])
        grown.to_csv(source_csv, index=False)
        pool, manifest = select_pool(source_csv, dataset_csv, size=200, target=150,
                                     oversample=50)
        assert not set(pool["text"]) & set(copies)
        assert manifest["stages"]["dropped_near_duplicate_of_dataset"] >= 1

    def test_manifest_carries_no_text(self, corpus):
        source_csv, dataset_csv, _, _ = corpus
        pool, manifest = select_pool(source_csv, dataset_csv, size=100, target=80)
        dumped = json.dumps(manifest)
        assert not any(text in dumped for text in pool["text"])

    def test_candidates_file_has_no_source_label(self, pool_dir):
        records = json.loads((pool_dir / "candidates.json").read_text())
        assert all(set(record) == {"id", "text"} for record in records)


class TestSelectRefuses:
    def test_a_source_unrelated_to_the_dataset(self, corpus, tmp_path):
        _, dataset_csv, _, _ = corpus
        rng = np.random.default_rng(1)
        other = pd.DataFrame({"Content": [_sentence(rng, 40) for _ in range(50)],
                              "Label": "0"})
        other_csv = tmp_path / "other.csv"
        other.to_csv(other_csv, index=False)
        with pytest.raises(LabelPoolError, match="no dataset row occurs in the source"):
            select_pool(other_csv, dataset_csv, size=10, target=5)

    def test_a_source_without_the_text_column(self, corpus, tmp_path):
        _, dataset_csv, source, _ = corpus
        bad = tmp_path / "bad.csv"
        source.rename(columns={"Content": "body"}).to_csv(bad, index=False)
        with pytest.raises(LabelPoolError, match="no Content column"):
            select_pool(bad, dataset_csv, size=10, target=5)

    def test_a_size_the_strata_cannot_fill(self, corpus):
        source_csv, dataset_csv, _, _ = corpus
        with pytest.raises(LabelPoolError, match="left short"):
            select_pool(source_csv, dataset_csv, size=2950, target=100)

    def test_overwriting_a_pool_that_may_have_labels(self, corpus, pool_dir):
        source_csv, dataset_csv, _, _ = corpus
        pool, manifest = select_pool(source_csv, dataset_csv, size=50, target=40)
        with pytest.raises(LabelPoolError, match="already holds a pool"):
            write_pool(pool, manifest, pool_dir)


class TestVerifyPoolRefuses:
    def _pool(self, texts):
        return pd.DataFrame({"candidate_id": [f"c{i:04d}" for i in range(len(texts))],
                             "source_row": range(len(texts)), "source_label": 0,
                             "n_words": [len(t.split()) for t in texts], "text": texts})

    def test_a_candidate_that_is_already_a_dataset_row(self):
        dataset = pd.Series(["bak dem fin", "gor lus mat"])
        with pytest.raises(LabelPoolError, match="already rows of the dataset"):
            verify_pool(self._pool(["nex pik rot", "gor lus mat"]), dataset)

    def test_a_repeated_candidate(self):
        with pytest.raises(LabelPoolError, match="repeats 1 text"):
            verify_pool(self._pool(["nex pik rot", "nex pik rot"]), pd.Series(["bak dem"]))

    def test_text_outside_the_dataset_form(self):
        with pytest.raises(LabelPoolError, match="not in the dataset's text form"):
            verify_pool(self._pool(["Nex pik, rot!"]), pd.Series(["bak dem"]))


class TestIngest:
    def test_agreement_single_labels_and_adjudication(self, corpus, pool_dir, tmp_path):
        _, dataset_csv, _, _ = corpus
        ids = pd.read_csv(pool_dir / "pool.csv", dtype=str)["candidate_id"].tolist()
        first = {ids[0]: "E", ids[1]: "N", ids[2]: "E", ids[3]: "N", ids[4]: "S", ids[5]: "E"}
        second = {ids[0]: "E", ids[1]: "N", ids[2]: "N", ids[3]: "E", ids[6]: "N", ids[7]: "S"}
        first[ids[7]] = "N"                               # usable or not: a disagreement
        ruled = {ids[2]: "E"}
        paths = [_export(tmp_path / "a.csv", pool_dir, "ann_a", first),
                 _export(tmp_path / "b.csv", pool_dir, "ann_b", second),
                 _export(tmp_path / "adj.csv", pool_dir, ADJUDICATOR, ruled)]
        new_rows, disagreements, summary, out = ingest(
            paths, pool_dir=pool_dir, dataset_csv=dataset_csv)

        pool = pd.read_csv(pool_dir / "pool.csv", dtype=str).set_index("candidate_id")
        got = dict(zip(new_rows["Original_Message"], new_rows["Extremism_Label"]))
        assert got == {
            pool.loc[ids[0], "text"]: "EXTREMIST",       # agreed
            pool.loc[ids[1], "text"]: "NON_EXTREMIST",   # agreed
            pool.loc[ids[2], "text"]: "EXTREMIST",       # adjudicated
            pool.loc[ids[5], "text"]: "EXTREMIST",       # single
            pool.loc[ids[6], "text"]: "NON_EXTREMIST",   # single
        }
        assert sorted(disagreements["candidate_id"]) == sorted([ids[3], ids[7]])
        assert summary["status_counts"]["unusable"] == 1
        pair = summary["pairs"][0]
        assert pair["n_both_labelled"] == 5 and pair["raw_agreement"] == 0.4
        assert -1 <= pair["cohen_kappa"] <= 1
        assert list(pd.read_csv(out / "new_rows.csv").columns) == [
            "Original_Message", "Extremism_Label"]
        assert not any(text in (out / "agreement.json").read_text()
                       for text in pool["text"])

    def test_target_keeps_the_first_resolved_posts_in_pool_order(
            self, corpus, pool_dir, tmp_path):
        _, dataset_csv, _, _ = corpus
        pool = pd.read_csv(pool_dir / "pool.csv", dtype=str)
        labels = {c: "N" for c in pool["candidate_id"][::-1]}
        path = _export(tmp_path / "a.csv", pool_dir, "ann_a", labels)
        new_rows, _, summary, _ = ingest([path], pool_dir=pool_dir, dataset_csv=dataset_csv)
        assert new_rows["Original_Message"].tolist() == pool["text"].tolist()[:150]
        assert summary["resolved_beyond_target"] == 50 and summary["still_needed"] == 0


class TestIngestRefuses:
    def _pool(self, pool_dir):
        return pd.read_csv(pool_dir / "pool.csv", dtype=str, keep_default_na=False)

    def test_labels_for_another_pool(self, pool_dir, tmp_path):
        pool = self._pool(pool_dir)
        path = _export(tmp_path / "a.csv", pool_dir, "ann_a",
                       {pool["candidate_id"][0]: "E"}, pool_id="000000000000")
        with pytest.raises(LabelPoolError, match="labels are for pool"):
            read_exports([path], pool)

    def test_a_candidate_that_is_not_in_the_pool(self, pool_dir, tmp_path):
        path = _export(tmp_path / "a.csv", pool_dir, "ann_a", {"c9999": "E"})
        with pytest.raises(LabelPoolError, match="not in the pool"):
            read_exports([path], self._pool(pool_dir))

    def test_a_label_outside_e_n_s(self, pool_dir, tmp_path):
        pool = self._pool(pool_dir)
        path = _export(tmp_path / "a.csv", pool_dir, "ann_a",
                       {pool["candidate_id"][0]: "EXTREMIST"})
        with pytest.raises(LabelPoolError, match="unknown label"):
            read_exports([path], pool)

    def test_two_labels_from_one_annotator_for_one_post(self, pool_dir, tmp_path):
        pool = self._pool(pool_dir)
        candidate = pool["candidate_id"][0]
        old = _export(tmp_path / "old.csv", pool_dir, "ann_a", {candidate: "E"})
        new = _export(tmp_path / "new.csv", pool_dir, "ann_a", {candidate: "N"})
        with pytest.raises(LabelPoolError, match="two different labels"):
            read_exports([old, new], pool)

    def test_a_pool_that_overlaps_the_dataset(self, corpus, pool_dir, tmp_path):
        _, dataset_csv, _, _ = corpus
        pool = self._pool(pool_dir)
        dataset = pd.read_csv(dataset_csv)
        dataset.loc[0, "Original_Message"] = pool["text"][0]
        dataset.to_csv(dataset_csv, index=False)
        path = _export(tmp_path / "a.csv", pool_dir, "ann_a", {pool["candidate_id"][0]: "E"})
        with pytest.raises(LabelPoolError, match="already rows of the dataset"):
            ingest([path], pool_dir=pool_dir, dataset_csv=dataset_csv)
