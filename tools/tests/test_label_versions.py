"""Behavioural and adversarial tests for tools/label_versions.py on synthetic text."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

from label_versions import (
    COLUMNS,
    LABELS_V2_CSV,
    LabelVersionError,
    export,
    load_labels,
    problems,
)

RECORD_COLUMNS = ["candidate_id", "row_id", "source_row", "source_label", "annotator", "label", "flag"]

# row_id, part, label_v1, label_v2, changed, basis
GOOD_ROWS = [
    ("ex_000000", "original", "EXTREMIST", "EXTREMIST", "0", ""),
    ("ex_000001", "original", "EXTREMIST", "NON_EXTREMIST", "1", "A1"),
    ("ex_000002", "original", "NON_EXTREMIST", "EXTREMIST", "1", "A2"),
    ("ex_000003", "original", "NON_EXTREMIST", "NON_EXTREMIST", "0", ""),
    ("ex_000004", "pool_x", "NON_EXTREMIST", "EXTREMIST", "1", "CORE"),
    ("ex_000005", "pool_x", "EXTREMIST", "NON_EXTREMIST", "1", "A1"),
    ("ex_000006", "pool_x_unusable", "UNUSABLE", "EXTREMIST", "1", "A2"),
]


@pytest.fixture
def study(tmp_path):
    """A seven-row dataset, its expansion records, two rulings and a correct label file."""
    data = tmp_path / "data"
    (data / "expansion").mkdir(parents=True)
    (data / "labels").mkdir()
    own = ["EXTREMIST", "EXTREMIST", "NON_EXTREMIST", "NON_EXTREMIST", "NON_EXTREMIST", "EXTREMIST", "EXTREMIST"]
    pd.DataFrame({"Original_Message": [f"synthetic post number {i} about nothing" for i in range(7)],
                  "Extremism_Label": own}).to_csv(data / "dataset.csv", index=False)
    pd.DataFrame([["c1", "ex_000004", "10", "0", "A1", "N", ""], ["c2", "ex_000005", "11", "1", "A2", "E", ""],
                  ["c3", "", "12", "0", "A1", "S", ""]],
                 columns=RECORD_COLUMNS).to_csv(data / "expansion/pool_x_labels.csv", index=False)
    pd.DataFrame([["c3", "ex_000006", "12", "0", "rulings_v1", "E", ""]],
                 columns=RECORD_COLUMNS).to_csv(data / "expansion/pool_x_unusable_labels.csv", index=False)
    rulings = {"cases": {"A1": {"allows": ["N"]}, "A2": {"allows": ["E"]}, "A6": {"allows": ["E", "N"]},
                         "D4": {"allows": []}},
               "other_bases": {"CORE": {"allows": ["E"]}, "NONE": {"allows": ["N"], "first_label_only": True}}}
    (data / "labels/case_rulings_v1.json").write_text(json.dumps(rulings))
    labels = data / "labels/labels_v2.csv"
    pd.DataFrame(GOOD_ROWS, columns=COLUMNS).to_csv(labels, index=False)
    return {"labels_csv": labels, "rulings_json": data / "labels/case_rulings_v1.json",
            "dataset_csv": data / "dataset.csv", "expansion_dir": data / "expansion"}


def rewrite(study, change):
    frame = pd.read_csv(study["labels_csv"], dtype=str, keep_default_na=False)
    frame = change(frame)
    frame.to_csv(study["labels_csv"], index=False)
    return problems(**study)


def set_cells(row, **cells):
    def change(frame):
        for column, value in cells.items():
            frame.loc[row, column] = value
        return frame
    return change


class TestCommittedFile:
    def test_committed_label_file_is_consistent(self):
        assert problems() == []

    def test_committed_file_carries_no_text_column(self):
        assert list(pd.read_csv(LABELS_V2_CSV, nrows=1).columns) == COLUMNS

    def test_v1_is_the_datasets_own_label_for_split_v1(self):
        """The revision must never rewrite the labels split v1 was drawn on."""
        from split_protocol import reconstruct_v1_split

        split_v1 = reconstruct_v1_split()
        v1 = load_labels("v1")
        assert not v1["row_id"].duplicated().any()
        v1 = v1.set_index("row_id")["label"]
        assert set(split_v1["row_id"]) <= set(v1.index)
        assert (v1.loc[split_v1["row_id"]].to_numpy() == split_v1["label"].to_numpy()).all()

    def test_v2_is_the_label_of_the_committed_split(self):
        """The study's split carries label version v2: the same rows, and the same label for each."""
        from repo_paths import SPLIT_ASSIGNMENTS_CSV

        split = pd.read_csv(SPLIT_ASSIGNMENTS_CSV, dtype={"row_id": str})
        v2 = load_labels("v2")
        assert sorted(split["row_id"]) == sorted(v2["row_id"])
        v2 = v2.set_index("row_id")["label"]
        assert (v2.loc[split["row_id"]].to_numpy() == split["label"].to_numpy()).all()
        # The two versions differ, so the check above cannot pass on v1 labels.
        v1 = load_labels("v1").set_index("row_id")["label"]
        shared = split[split["row_id"].isin(v1.index)]
        assert (v1.loc[shared["row_id"]].to_numpy() != shared["label"].to_numpy()).any()


class TestRefusals:
    def test_good_file_passes(self, study):
        assert problems(**study) == []

    def test_rewritten_v1_label_is_refused(self, study):
        found = rewrite(study, set_cells(0, label_v1="NON_EXTREMIST", changed="1", basis="A2"))
        assert any("label_v1" in problem for problem in found)

    def test_change_its_basis_cannot_justify_is_refused(self, study):
        # A1 was ruled non-extremist: it cannot be the reason a row became extremist.
        found = rewrite(study, set_cells(2, basis="A1"))
        assert any("ex_000002" in problem and "only justifies" in problem for problem in found)

    def test_split_ruling_justifies_both_directions(self, study):
        assert rewrite(study, set_cells(1, basis="A6")) == []
        assert rewrite(study, set_cells(2, basis="A6")) == []

    def test_principle_is_never_a_basis(self, study):
        found = rewrite(study, set_cells(2, basis="D4"))
        assert any("ex_000002" in problem for problem in found)

    def test_annotators_label_is_not_changed_where_no_ruling_applies(self, study):
        # "Nothing the rulings cover" may label an unusable post; it may not overturn an annotator.
        found = rewrite(study, set_cells(1, basis="NONE"))
        assert any("ex_000001" in problem and "no ruling covers" in problem for problem in found)

    def test_unknown_basis_is_refused(self, study):
        found = rewrite(study, set_cells(1, basis="Z9"))
        assert any("not a ruling" in problem for problem in found)

    def test_change_without_basis_is_refused(self, study):
        found = rewrite(study, set_cells(1, basis=""))
        assert any("not a ruling" in problem for problem in found)

    def test_wrong_changed_flag_is_refused(self, study):
        found = rewrite(study, set_cells(1, changed="0"))
        assert any("`changed` flag" in problem for problem in found)

    def test_basis_on_unchanged_row_is_refused(self, study):
        found = rewrite(study, set_cells(0, basis="A2"))
        assert any("unchanged rows carry a basis" in problem for problem in found)

    def test_missing_row_is_refused(self, study):
        found = rewrite(study, lambda frame: frame.drop(index=3))
        assert any("once each, in order" in problem for problem in found)

    def test_reordered_rows_are_refused(self, study):
        found = rewrite(study, lambda frame: frame.iloc[::-1])
        assert any("once each, in order" in problem for problem in found)

    def test_wrong_part_is_refused(self, study):
        found = rewrite(study, set_cells(4, part="original"))
        assert any("part" in problem for problem in found)

    def test_post_first_labelled_by_the_revision_must_match_the_dataset(self, study):
        found = rewrite(study, set_cells(6, label_v2="NON_EXTREMIST", basis="NONE"))
        assert any("first labelled by the revision" in problem for problem in found)

    def test_unusable_v1_on_an_annotated_row_is_refused(self, study):
        found = rewrite(study, set_cells(4, label_v1="UNUSABLE"))
        assert any("label_v1" in problem for problem in found)

    def test_extra_column_is_refused(self, study):
        found = rewrite(study, lambda frame: frame.assign(text="some dataset text"))
        assert any("columns" in problem for problem in found)


class TestLoadAndExport:
    def test_versions_load_as_recorded(self, study):
        v1 = load_labels("v1", study["labels_csv"])
        v2 = load_labels("v2", study["labels_csv"])
        assert v1["label"].tolist() == [1, 1, 0, 0, 0, 1]          # the unusable post has no v1 label
        assert v2["label"].tolist() == [1, 0, 1, 0, 1, 0, 1]
        with pytest.raises(LabelVersionError):
            load_labels("v3", study["labels_csv"])

    def test_export_writes_under_external_only(self, study, tmp_path):
        external = tmp_path / "external"
        with pytest.raises(LabelVersionError):
            export("v2", tmp_path / "data/dataset_v2.csv", study["labels_csv"], study["dataset_csv"], external)
        assert not (tmp_path / "data/dataset_v2.csv").exists()

        path, count = export("v2", external / "out/dataset_v2.csv", study["labels_csv"], study["dataset_csv"], external)
        written = pd.read_csv(path)
        assert count == 7 and len(written) == 7
        assert written["Extremism_Label"].tolist()[:3] == ["EXTREMIST", "NON_EXTREMIST", "EXTREMIST"]
        assert written["Original_Message"].str.startswith("synthetic post number").all()
