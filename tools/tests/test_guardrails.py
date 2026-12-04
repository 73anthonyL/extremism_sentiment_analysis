"""Adversarial tests: each asserts that a specific failure is CAUGHT.

A verification toolkit that only ever passes is worthless. Every test here
introduces a defect that has either already occurred in this repository or is
the direct analogue of one, and asserts the tooling refuses it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

import notebook_kit as nk
from conftest import (
    FRAMING_WORDS,
    IDENTITY_WORDS,
    TEST_POSITIVES,
    TEST_ROWS,
    TOPICAL_WORDS,
    base_meta,
    corrupt_json_field,
    synthetic_attributions,
)
from attributions import (
    AttributionArtifactError,
    list_runs,
    load_attributions,
    load_run,
    validate_meta,
    write_run,
)
from metrics_core import compute_binary_metrics, recompute_from_confusion
from probs_artifact import ProbsArtifactError, load_probs
from repo_paths import (
    DATA_DIR,
    DATASET_CSV,
    DATASET_V1_RAW_ROWS,
    EXPECTED_SPLIT_COUNTS,
    LABEL_VERSION,
    PROCESSED_ROW_COUNT,
    SPLIT_ASSIGNMENTS_CSV,
    SPLIT_V1_COUNTS,
    SPLIT_V1_ROW_COUNT,
    STUDY_LABELS_CSV,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
)
from split_protocol import (
    RAW_LABEL_COL,
    RAW_TEXT_COL,
    SplitProtocolError,
    build_file_dataset,
    build_processed_dataset,
    reconstruct_split_assignments,
    reconstruct_v1_split,
    rows_moved_from_v1,
    split_counts,
    verify_assignments,
)
from validate_results_folder import validate_folder

ALL_WORDS = FRAMING_WORDS + IDENTITY_WORDS + TOPICAL_WORDS


def committed_mirror():
    """splits/split_assignments.csv, sorted by row id."""
    mirror = pd.read_csv(SPLIT_ASSIGNMENTS_CSV).sort_values("row_id").reset_index(drop=True)
    return mirror[["row_id", "label", "text_hash", "split"]]


def new_problems(assignments):
    """(ok, problems) of `verify_assignments`, without what it also holds against the clean reconstruction.

    The clean reconstruction has no problem while results_summary/foundation/ belongs to the
    current dataset version (`test_reconstruction_reproduces_published_counts` requires it). When
    that folder is older, `verify_assignments` reports its counts for every assignment alike,
    which says nothing about the one under test.
    """
    _, baseline = verify_assignments(reconstruct_split_assignments())
    ok, problems = verify_assignments(assignments)
    return ok, [problem for problem in problems if problem not in baseline]


def swap_splits(assignments, first, second):
    """A copy of `assignments` in which the rows at two index labels have traded splits."""
    out = assignments.copy()
    out.loc[first, "split"] = assignments.loc[second, "split"]
    out.loc[second, "split"] = assignments.loc[first, "split"]
    return out


def write_label_table(path, change=None):
    """Write the study's label table to `path`, after `change(table)` if given."""
    table = pd.read_csv(STUDY_LABELS_CSV, dtype=str, keep_default_na=False)
    if change is not None:
        table = change(table)
    table.to_csv(path, index=False)
    return path


FLIPPED = {"EXTREMIST": "NON_EXTREMIST", "NON_EXTREMIST": "EXTREMIST"}


def _reordered(table):
    order = list(table.index)
    order[10], order[11] = order[11], order[10]
    return table.loc[order]


def _missing_a_row(table):
    return table.drop(index=table.index[len(table) // 2])


def _repeated_row(table):
    return pd.concat([table.iloc[:5], table.iloc[4:]])


def _label_v1_not_the_files(table):
    row = table.index[table["label_v1"].isin(FLIPPED)][0]
    table.loc[row, "label_v1"] = FLIPPED[table.loc[row, "label_v1"]]
    return table


def _row_without_a_study_label(table):
    table.loc[table.index[3], f"label_{LABEL_VERSION}"] = ""
    return table


def _revision_first_row_relabelled(table):
    # A post the revision labelled first entered the dataset file with that label.
    row = table.index[~table["label_v1"].isin(FLIPPED)][0]
    column = f"label_{LABEL_VERSION}"
    table.loc[row, column] = FLIPPED[table.loc[row, column]]
    return table


def _without_the_study_label_column(table):
    return table.drop(columns=[f"label_{LABEL_VERSION}"])


# (defect, what the refusal must say)
LABEL_TABLE_DEFECTS = [
    (_reordered, r"does not list the dataset's \d+ rows once each, in order"),
    (_missing_a_row, r"does not list the dataset's \d+ rows once each, in order"),
    (_repeated_row, r"does not list the dataset's \d+ rows once each, in order"),
    (_label_v1_not_the_files, r"label_v1 .*is not the dataset file's own label"),
    (_row_without_a_study_label, rf"1 row\(s\) have no label_{LABEL_VERSION} label"),
    (_revision_first_row_relabelled, r"a row with no v1 label does not carry the dataset file's label"),
    (_without_the_study_label_column, rf"missing column\(s\) \['label_{LABEL_VERSION}'\]"),
]


def study_labels(reader, labels_csv):
    """The study labels in row order, read by split_protocol or by the kit (as notebook 00 does)."""
    if reader == "split_protocol":
        return build_processed_dataset(labels_csv=labels_csv)["label"].to_numpy()
    table = pd.read_csv(labels_csv, dtype=str, keep_default_na=False)
    return nk.apply_label_version(build_file_dataset(), table, nk.LABEL_VERSION)


LABEL_TABLE_READERS = {"split_protocol": SplitProtocolError, "notebook_kit": nk.SplitIntegrityError}
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, validation, test: what notebook 00's CONFIG passes to the kit


class TestSplitProtocol:
    """Split v2: every row of split v1 keeps its split, the rows added since are dealt 70/15/15."""

    # --- the frozen split is reproduced ---------------------------------------------------------

    def test_reconstruction_has_the_frozen_counts(self):
        assignments = reconstruct_split_assignments()
        assert len(assignments) == PROCESSED_ROW_COUNT == sum(c[0] for c in EXPECTED_SPLIT_COUNTS.values())
        assert not assignments["row_id"].duplicated().any()
        assert split_counts(assignments) == EXPECTED_SPLIT_COUNTS
        # Of everything verify_assignments checks, only the published foundation counts are left
        # to the next test.
        _, problems = verify_assignments(assignments)
        assert [p for p in problems if "published foundation counts" not in p] == []

    def test_reconstruction_reproduces_published_counts(self):
        """The frozen constants and results_summary/foundation/ are two records of one split."""
        assignments = reconstruct_split_assignments()
        ok, problems = verify_assignments(assignments)
        assert ok, f"reconstruction no longer matches the foundation: {problems}"
        assert split_counts(assignments) == EXPECTED_SPLIT_COUNTS

    def test_committed_mirror_matches_reconstruction(self):
        """The mirror has been stale before; the tests are where that is caught now."""
        pd.testing.assert_frame_equal(
            committed_mirror(),
            reconstruct_split_assignments()[["row_id", "label", "text_hash", "split"]],
        )

    def test_study_dataset_is_every_row_on_the_study_label_version(self):
        processed, file_rows = build_processed_dataset(), build_file_dataset()
        assert len(processed) == PROCESSED_ROW_COUNT
        pd.testing.assert_frame_equal(processed.drop(columns="label"), file_rows.drop(columns="label"))
        table = pd.read_csv(STUDY_LABELS_CSV, dtype=str, keep_default_na=False)
        expected = table[f"label_{LABEL_VERSION}"].map({"NON_EXTREMIST": 0, "EXTREMIST": 1})
        assert processed["label"].tolist() == expected.tolist()
        # The table is applied, not the file's own label column.
        assert (processed["label"] != file_rows["label"]).any()
        assert int((processed["label"] == 0).sum()) == sum(c[1] for c in EXPECTED_SPLIT_COUNTS.values())
        assert int((processed["label"] == 1).sum()) == sum(c[2] for c in EXPECTED_SPLIT_COUNTS.values())

    # --- split v1 is kept -----------------------------------------------------------------------

    def test_split_v1_is_still_reproduced(self):
        v1 = reconstruct_v1_split()
        assert len(v1) == SPLIT_V1_ROW_COUNT and not v1["row_id"].duplicated().any()
        assert split_counts(v1) == SPLIT_V1_COUNTS
        # It is the first block of the file, on the file's own labels (label version v1).
        first_block = build_file_dataset().iloc[:SPLIT_V1_ROW_COUNT].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            v1[["row_id", "label", "text_hash"]], first_block[["row_id", "label", "text_hash"]]
        )

    def test_every_row_of_split_v1_keeps_its_split_in_the_committed_mirror(self):
        v1, mirror = reconstruct_v1_split(), committed_mirror()
        joined = v1.merge(mirror, on="row_id", how="left", suffixes=("_v1", ""))
        assert len(joined) == SPLIT_V1_ROW_COUNT
        assert joined["split"].notna().all(), "a row of split v1 is not in the committed mirror"
        assert (joined["split"] == joined["split_v1"]).all()
        assert (joined["text_hash"] == joined["text_hash_v1"]).all()
        assert rows_moved_from_v1(mirror) == 0
        # Same rows per split as in v1; the labels beside them are the study's, not v1's.
        kept = mirror[mirror["row_id"].isin(v1["row_id"])]
        assert {name: counts[0] for name, counts in split_counts(kept).items()} == {
            name: counts[0] for name, counts in SPLIT_V1_COUNTS.items()
        }

    def test_no_training_or_validation_row_of_v1_is_test_data_in_v2(self):
        v1, mirror = reconstruct_v1_split(), committed_mirror()
        v2_test = set(mirror.loc[mirror["split"] == "test", "row_id"])
        v1_test = set(v1.loc[v1["split"] == "test", "row_id"])
        v1_seen = set(v1.loc[v1["split"].isin(["train", "validation"]), "row_id"])
        assert len(v1_test) == SPLIT_V1_COUNTS["test"][0]
        assert len(v1_seen) == SPLIT_V1_COUNTS["train"][0] + SPLIT_V1_COUNTS["validation"][0]
        assert not (v1_seen & v2_test), "a post models were fitted or tuned on under v1 is test data under v2"
        assert v1_test <= v2_test
        # The rest of the v2 test split is rows that were in no split before.
        assert len(v2_test - v1_test) == EXPECTED_SPLIT_COUNTS["test"][0] - SPLIT_V1_COUNTS["test"][0]
        assert not ((v2_test - v1_test) & set(v1["row_id"]))

    def test_appended_rows_do_not_move_split_v1(self, tmp_path):
        """dataset.csv grows by appending; split v1 reads its first block only."""
        n_appended = 500
        grown = tmp_path / "dataset.csv"
        extra = "".join(
            f"\r\nappended post number {i} that no split has seen,EXTREMIST" for i in range(n_appended)
        )
        grown.write_bytes(DATASET_CSV.read_bytes() + extra.encode("utf-8"))
        assert len(pd.read_csv(DATASET_CSV)) >= DATASET_V1_RAW_ROWS

        # Existing rows keep their ids, hashes and labels; the appended rows continue the numbering.
        file_rows, grown_rows = build_file_dataset(), build_file_dataset(grown)
        assert len(grown_rows) == len(file_rows) + n_appended
        pd.testing.assert_frame_equal(grown_rows.iloc[: len(file_rows)], file_rows)

        v1 = reconstruct_v1_split()
        v1_grown = reconstruct_v1_split(dataset_csv=grown)
        pd.testing.assert_frame_equal(v1_grown, v1)
        assert rows_moved_from_v1(committed_mirror(), v1_assignments=v1_grown) == 0

        # The study dataset does not grow with the file: the label table has to cover every row.
        with pytest.raises(SplitProtocolError, match="does not list the dataset's"):
            build_processed_dataset(grown)

        # With the label table extended too, the recipe deals an assignment that is not the frozen
        # one. It is refused; even then no row of split v1 has moved.
        def with_the_appended_rows(table):
            added = grown_rows.iloc[len(file_rows):]
            names = added["label"].map({1: "EXTREMIST", 0: "NON_EXTREMIST"})
            lines = pd.DataFrame({"row_id": added["row_id"], "part": "pool_x", "label_v1": names,
                                  f"label_{LABEL_VERSION}": names, "changed": "0", "basis": ""})
            return pd.concat([table, lines[table.columns]], ignore_index=True)

        grown_labels = write_label_table(tmp_path / "labels_grown.csv", with_the_appended_rows)
        everything = build_processed_dataset(grown, labels_csv=grown_labels)
        assert len(everything) == PROCESSED_ROW_COUNT + n_appended
        redealt = reconstruct_split_assignments(everything, v1_assignments=v1_grown)
        assert rows_moved_from_v1(redealt) == 0
        ok, problems = verify_assignments(redealt)
        assert not ok
        assert f"row count {len(everything)} != expected {PROCESSED_ROW_COUNT}" in problems

    def test_label_edited_in_place_in_the_first_block_is_refused(self, tmp_path):
        """A row of dataset.csv is never edited: one changed label in the v1 block deals another split."""
        raw = pd.read_csv(DATASET_CSV, dtype=str, keep_default_na=False)
        untouched = tmp_path / "untouched.csv"
        raw.to_csv(untouched, index=False)
        pd.testing.assert_frame_equal(reconstruct_v1_split(dataset_csv=untouched), reconstruct_v1_split())

        raw.loc[0, RAW_LABEL_COL] = FLIPPED[raw.loc[0, RAW_LABEL_COL]]
        edited = tmp_path / "edited.csv"
        raw.to_csv(edited, index=False)
        with pytest.raises(SplitProtocolError, match="split v1 is not reproduced"):
            reconstruct_v1_split(dataset_csv=edited)
        with pytest.raises(nk.SplitIntegrityError, match="split v1 is not reproduced"):
            nk.reproduce_split_v1(build_file_dataset(edited, raw_rows=DATASET_V1_RAW_ROWS), *SPLIT_RATIOS)

    def test_dataset_without_the_rows_of_split_v1_unchanged_is_refused(self):
        processed, v1 = build_processed_dataset(), reconstruct_v1_split()
        row = processed.index[processed["row_id"] == v1["row_id"].iloc[7]][0]
        retyped = processed.copy()
        retyped.loc[row, "text_hash"] = "0" * 16
        for damaged in (retyped, processed.drop(index=row)):
            with pytest.raises(SplitProtocolError, match="does not hold the rows of split v1 unchanged"):
                reconstruct_split_assignments(damaged, v1_assignments=v1)
            with pytest.raises(nk.SplitIntegrityError, match="does not hold the rows of split v1 unchanged"):
                nk.extend_split_v1(damaged, v1, *SPLIT_RATIOS)

    # --- a wrong assignment is refused ----------------------------------------------------------

    def test_wrong_split_counts_are_rejected(self):
        assignments = reconstruct_split_assignments()
        in_v1 = assignments["row_id"].isin(reconstruct_v1_split()["row_id"])
        # A row added in v2, so that nothing but the class counts can refuse the assignment.
        index = assignments.index[(assignments["split"] == "test") & ~in_v1][0]
        assignments.loc[index, "split"] = "train"
        assert rows_moved_from_v1(assignments) == 0
        ok, problems = verify_assignments(assignments)
        assert not ok
        for name in ("test", "train"):
            expected = EXPECTED_SPLIT_COUNTS[name]
            assert any(
                p.startswith(f"split '{name}' counts") and f"!= expected {expected}" in p for p in problems
            ), name
        assert not any(p.startswith("split 'validation' counts") and "!= expected" in p for p in problems)

    def test_moved_v1_row_is_refused_even_with_the_frozen_class_counts(self):
        """Two rows with the same label trade splits: the class counts cannot see it."""
        assignments = reconstruct_split_assignments()
        in_v1 = assignments["row_id"].isin(reconstruct_v1_split()["row_id"])
        negative = assignments["label"] == 0

        def first(mask):
            return assignments.index[mask & negative][0]

        v1_train = first(in_v1 & (assignments["split"] == "train"))
        v1_validation = first(in_v1 & (assignments["split"] == "validation"))
        added_test = first(~in_v1 & (assignments["split"] == "test"))
        cases = (
            (v1_train, added_test, 1),      # one v1 training row becomes test data
            (v1_train, v1_validation, 2),   # two v1 rows trade places
        )
        for first_row, second_row, n_moved in cases:
            tampered = swap_splits(assignments, first_row, second_row)
            assert len(tampered) == PROCESSED_ROW_COUNT
            assert split_counts(tampered) == EXPECTED_SPLIT_COUNTS
            assert rows_moved_from_v1(tampered) == n_moved
            ok, problems = new_problems(tampered)
            assert not ok
            assert problems == [f"{n_moved} row(s) of split v1 are missing or no longer in their v1 split"]

        # A v1 row that is gone counts as moved.
        assert rows_moved_from_v1(assignments.drop(index=v1_train)) == 1

    @pytest.mark.parametrize("reader", sorted(LABEL_TABLE_READERS))
    def test_untouched_copy_of_the_label_table_is_accepted(self, tmp_path, reader):
        copy = write_label_table(tmp_path / "labels.csv")
        assert study_labels(reader, copy).tolist() == build_processed_dataset()["label"].tolist()

    @pytest.mark.parametrize("reader", sorted(LABEL_TABLE_READERS))
    @pytest.mark.parametrize(
        "defect,message", LABEL_TABLE_DEFECTS, ids=[defect.__name__.strip("_") for defect, _ in LABEL_TABLE_DEFECTS]
    )
    def test_label_table_that_does_not_fit_the_file_is_refused(self, tmp_path, reader, defect, message):
        altered = write_label_table(tmp_path / "labels.csv", defect)
        with pytest.raises(LABEL_TABLE_READERS[reader], match=message):
            study_labels(reader, altered)

    # --- the kit deals the same split -----------------------------------------------------------

    def test_notebook_kit_deals_the_same_split(self):
        """Notebook 00 builds the split with the kit's copy of the recipe; the two must not drift."""
        assert SPLIT_RATIOS == (TRAIN_SIZE, VALIDATION_SIZE, TEST_SIZE)
        file_rows = build_file_dataset()
        table = pd.read_csv(STUDY_LABELS_CSV, dtype=str, keep_default_na=False)

        split_v1 = nk.reproduce_split_v1(build_file_dataset(raw_rows=nk.DATASET_V1_RAW_ROWS), *SPLIT_RATIOS)
        pd.testing.assert_frame_equal(split_v1, reconstruct_v1_split())

        processed = file_rows.copy()
        processed["label"] = nk.apply_label_version(file_rows, table, nk.LABEL_VERSION)
        pd.testing.assert_frame_equal(processed, build_processed_dataset())

        kit_split = nk.extend_split_v1(processed, split_v1, *SPLIT_RATIOS)
        pd.testing.assert_frame_equal(kit_split, reconstruct_split_assignments())
        assert nk.assert_split_counts(kit_split) == EXPECTED_SPLIT_COUNTS
        pd.testing.assert_frame_equal(kit_split[["row_id", "label", "text_hash", "split"]], committed_mirror())

    # --- the rows added since split v1 ----------------------------------------------------------

    def test_rows_added_after_the_split_are_recorded_and_clean(self):
        """Every row past the v1 block has a labelled, normal-form text and a provenance record."""
        from label_pool import normalise_text

        raw = pd.read_csv(DATASET_CSV, dtype=str, keep_default_na=False)
        added_raw = raw.iloc[DATASET_V1_RAW_ROWS:]
        assert set(added_raw[RAW_LABEL_COL]) <= {"EXTREMIST", "NON_EXTREMIST"}
        assert (added_raw[RAW_TEXT_COL].map(normalise_text) == added_raw[RAW_TEXT_COL]).all()
        assert not raw[RAW_TEXT_COL].map(normalise_text).duplicated().any()

        # The expansion records hold the label a row entered the file with: the file's own label.
        added = build_file_dataset().iloc[SPLIT_V1_ROW_COUNT:]
        assert len(added) == len(added_raw) == PROCESSED_ROW_COUNT - SPLIT_V1_ROW_COUNT
        records = pd.concat(
            [pd.read_csv(path, dtype=str, keep_default_na=False)
             for path in sorted((DATA_DIR / "expansion").glob("*_labels.csv"))], ignore_index=True)
        records = records[records["row_id"] != ""]
        assert not records["row_id"].duplicated().any()
        assert records["row_id"].tolist() == added["row_id"].tolist()
        expected = added["label"].map({1: "E", 0: "N"}).tolist()
        assert records["label"].tolist() == expected

        # They are exactly the rows split v2 dealt: in the mirror, and in no split under v1.
        mirror, v1 = committed_mirror(), reconstruct_v1_split()
        assert set(added["row_id"]) == set(mirror["row_id"]) - set(v1["row_id"])


class TestMetricConsistency:
    def test_recompute_agrees_with_sklearn(self):
        rng = np.random.default_rng(30)
        y_true = rng.integers(0, 2, 450)
        y_prob = rng.random(450)
        metrics = compute_binary_metrics(y_true, y_prob, 0.5)
        derived = recompute_from_confusion(metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"])
        for field, value in derived.items():
            assert metrics[field] == pytest.approx(value, abs=1e-9), field

    def test_corrupted_confusion_count_is_detected(self, golden_results_folder):
        before = validate_folder(golden_results_folder)
        corrupt_json_field(golden_results_folder / "metrics_test.json", "tn", 7)
        # Only what the corruption adds counts: a folder from an earlier dataset version has
        # problems of its own (see the next test), and they must not pass for the detection.
        problems = [p for p in validate_folder(golden_results_folder) if p not in before]
        assert any("accuracy" in problem for problem in problems)
        assert any(f"but the test split has {TEST_ROWS} rows" in problem for problem in problems)

    def test_unmodified_golden_folder_passes(self, golden_results_folder):
        assert validate_folder(golden_results_folder) == []

    def test_an_image_of_the_matrix_does_not_replace_the_csv(self, golden_results_folder):
        before = validate_folder(golden_results_folder)
        (golden_results_folder / "confusion_matrix_test.csv").unlink()
        (golden_results_folder / "confusion_matrix_test.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        problems = [p for p in validate_folder(golden_results_folder) if p not in before]
        assert any("missing confusion_matrix_test.csv" in problem for problem in problems)


class TestProbsArtifact:
    def test_text_column_is_refused(self, probs_dir):
        frame = pd.DataFrame(
            {"row_id": ["ex_000000"], "split": ["test"], "y_true": [1], "y_prob": [0.9],
             "text": ["some dataset text"]}
        )
        path = probs_dir / "leaky__test.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(ProbsArtifactError, match="text-bearing"):
            load_probs(path)

    def test_wrong_row_count_is_refused(self, probs_dir):
        frame = pd.DataFrame(
            {"row_id": [f"ex_{i:06d}" for i in range(100)], "split": "test",
             "y_true": [0, 1] * 50, "y_prob": [0.5] * 100}
        )
        path = probs_dir / "truncated__test.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(ProbsArtifactError, match="frozen protocol"):
            load_probs(path)

    def test_valid_artifact_loads(self, make_probs):
        paths = make_probs("synthetic")
        frame = load_probs(paths["test"], expected_split="test")
        assert len(frame) == TEST_ROWS
        assert int((frame["y_true"] == 1).sum()) == TEST_POSITIVES


class TestAttributionArtifact:
    """Only word-level aggregates may be committed; anything per-post is refused."""

    def test_valid_run_round_trips(self, results_dir, make_run):
        make_run("01_LOG-REG_TF-IDF", "run_a", ALL_WORDS)
        assert list_runs("01_LOG-REG_TF-IDF", results_dir) == ["run_a"]
        frame, meta = load_run("01_LOG-REG_TF-IDF", "run_a", results_dir)
        assert set(frame["word"]) == set(ALL_WORDS)
        assert meta["aggregation"] == "word"
        # sorted by mean_abs_attribution descending
        assert frame["mean_abs_attribution"].is_monotonic_decreasing

    def test_row_id_column_is_refused(self, tmp_path):
        frame = synthetic_attributions(ALL_WORDS)
        frame["row_id"] = "ex_000001"
        path = tmp_path / "leaky.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(AttributionArtifactError, match="per-post"):
            load_attributions(path)

    def test_text_column_is_refused(self, tmp_path):
        frame = synthetic_attributions(ALL_WORDS)
        frame["text"] = "a post"
        path = tmp_path / "leaky.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(AttributionArtifactError, match="per-post"):
            load_attributions(path)

    def test_phrase_in_word_column_is_refused(self, tmp_path):
        """A pasted fragment of a post cannot hide in the word column."""
        frame = synthetic_attributions(ALL_WORDS)
        frame.loc[0, "word"] = "should burn to the ground"
        path = tmp_path / "phrase.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(AttributionArtifactError, match="whitespace"):
            load_attributions(path)

    def test_extra_column_is_refused(self, tmp_path):
        frame = synthetic_attributions(ALL_WORDS)
        frame["std_attribution"] = 0.1
        path = tmp_path / "extra.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(AttributionArtifactError, match="unexpected columns"):
            load_attributions(path)

    def test_signed_mean_cannot_exceed_abs_mean(self, tmp_path):
        frame = synthetic_attributions(ALL_WORDS)
        frame.loc[0, "mean_attribution"] = frame.loc[0, "mean_abs_attribution"] + 1.0
        path = tmp_path / "inconsistent.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(AttributionArtifactError, match="exceeds mean_abs_attribution"):
            load_attributions(path)

    def test_support_beyond_posts_explained_is_refused(self, results_dir):
        frame = synthetic_attributions(ALL_WORDS)
        frame["support"] = 500
        meta = base_meta("T", "r", n_posts=200)
        with pytest.raises(AttributionArtifactError, match="n_posts_explained"):
            write_run("T", "r", frame, meta, results_dir=results_dir)

    def test_subword_aggregation_is_refused(self):
        meta = base_meta("T", "r")
        meta["aggregation"] = "subword"
        with pytest.raises(AttributionArtifactError, match="aggregation"):
            validate_meta(meta)

    def test_missing_meta_field_is_refused(self):
        meta = base_meta("T", "r")
        del meta["background_size"]
        with pytest.raises(AttributionArtifactError, match="background_size"):
            validate_meta(meta)

    def test_run_without_sidecar_is_not_a_run(self, results_dir):
        folder = results_dir / "T" / "attributions"
        folder.mkdir(parents=True)
        synthetic_attributions(ALL_WORDS).to_csv(folder / "orphan.csv", index=False)
        assert list_runs("T", results_dir) == []

    def test_validate_folder_flags_broken_run(self, results_dir, make_run):
        make_run("T", "run_a", ALL_WORDS)
        csv_path = results_dir / "T" / "attributions" / "run_a.csv"
        frame = pd.read_csv(csv_path)
        frame["row_id"] = "ex_000000"
        frame.to_csv(csv_path, index=False)
        problems = validate_folder(results_dir / "T")
        assert any("per-post" in p for p in problems)


class TestRunManifest:
    """Committed artifacts are hashed; edits after the fact are detected."""

    @pytest.fixture
    def technique_folder(self, results_dir):
        folder = results_dir / "07_T"
        folder.mkdir()
        (folder / "metrics_test.json").write_text('{"accuracy": 0.88}')
        return folder

    def test_init_then_check_passes(self, results_dir, technique_folder):
        from run_manifest import check, init_manifest

        init_manifest("07_T", "07_T_run", "https://www.kaggle.com/code/u/nb", 3, "abc123",
                      results_dir=results_dir)
        assert check("07_T", results_dir) == []

    def test_edit_after_init_is_detected(self, results_dir, technique_folder):
        from run_manifest import check, init_manifest

        init_manifest("07_T", "07_T_run", "https://www.kaggle.com/code/u/nb", 3, "abc123",
                      results_dir=results_dir)
        (technique_folder / "metrics_test.json").write_text('{"accuracy": 0.95}')
        problems = check("07_T", results_dir)
        assert any("content changed" in p for p in problems)

    def test_text_bearing_asset_in_repo_is_refused(self, results_dir, technique_folder):
        from run_manifest import ManifestError, add_asset, init_manifest

        init_manifest("07_T", "07_T_run", "https://www.kaggle.com/code/u/nb", 3, "abc123",
                      results_dir=results_dir)
        with pytest.raises(ManifestError, match="git host"):
            add_asset("07_T", "local_attributions",
                      "https://github.com/u/repo/blob/main/local.csv", "0" * 64, 10,
                      contains_text=True, results_dir=results_dir)

    def test_relative_path_location_is_refused(self, results_dir, technique_folder):
        from run_manifest import ManifestError, add_asset, init_manifest

        init_manifest("07_T", "07_T_run", "https://www.kaggle.com/code/u/nb", 3, "abc123",
                      results_dir=results_dir)
        with pytest.raises(ManifestError, match="must use one of"):
            add_asset("07_T", "weights", "outputs/model.bin", "0" * 64, 10, results_dir=results_dir)
