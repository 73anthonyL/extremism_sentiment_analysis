"""Deterministic reconstruction and verification of the frozen dataset split.

The split assignment is frozen, but it is also *derivable*: notebook 00 builds it
from `data/dataset.csv` and `data/labels/labels_v2.csv` with a fixed seed and a
fixed recipe. That makes the committed `splits/split_assignments.csv` a mirror
of a computation rather than an irreplaceable primary artifact.

The study dataset (dataset v2) is every row of `data/dataset.csv`, labelled by
label version v2. Split v2 has two parts:

* the rows of split v1 (the first 2,999) stay in their v1 split. That split is
  reproduced exactly as before, stratified on the file's own labels (label
  version v1), and checked against the v1 class counts;
* the rows appended since are dealt 70/15/15 by the same nested stratified
  recipe and seed, stratified on their v2 labels.

So no post that was training or validation data under v1 is test data under
v2, and the v1 test posts are a fixed subset of the v2 test split.

Reconstruction here is verified against `results_summary/foundation/` before it is
trusted. If the regenerated counts do not match the published ones exactly, the
reconstruction is rejected rather than the foundation being overwritten.
"""

import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from repo_paths import (
    DATASET_CSV,
    DATASET_V1_RAW_ROWS,
    EXPECTED_SPLIT_COUNTS,
    LABEL_VERSION,
    PROCESSED_ROW_COUNT,
    RANDOM_SEED,
    SPLIT_LABEL_DISTRIBUTION_CSV,
    SPLIT_V1_COUNTS,
    SPLIT_V1_ROW_COUNT,
    STUDY_LABELS_CSV,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
)


class SplitProtocolError(RuntimeError):
    """The dataset, its labels or the split do not fit the frozen protocol."""

# Raw column names in data/dataset.csv.
RAW_TEXT_COL = "Original_Message"
RAW_LABEL_COL = "Extremism_Label"

LABEL_MAP = {
    "NON_EXTREMIST": 0,
    "NON-EXTREMIST": 0,
    "NON EXTREMIST": 0,
    "NOT_EXTREMIST": 0,
    "NOT EXTREMIST": 0,
    "0": 0,
    0: 0,
    "EXTREMIST": 1,
    "1": 1,
    1: 1,
}

TEXT_HASH_CHARS = 16


def sha256_text(value, n_chars=TEXT_HASH_CHARS):
    """Stable short SHA-256 of a text value, matching notebook 00's recipe."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:n_chars]


def clean_text(text):
    """Collapse whitespace and strip -- notebook 00's only text normalization."""
    text = "" if pd.isna(text) else str(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_label(value):
    """Map a raw label cell to 0/1, or NaN when unmappable."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, np.integer)):
        return LABEL_MAP.get(int(value), np.nan)
    if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
        return LABEL_MAP.get(int(value), np.nan)
    return LABEL_MAP.get(str(value).strip().upper(), np.nan)


def build_file_dataset(dataset_csv=DATASET_CSV, raw_rows=None):
    """The rows of data/dataset.csv with the file's own labels.

    Drops rows with empty text or an unmappable label, then assigns the stable
    `ex_NNNNNN` row IDs that every downstream artifact keys on. Row ID assignment
    depends on post-cleaning row order, so the drop must happen first.

    `raw_rows` reads only the first block of the file: DATASET_V1_RAW_ROWS is the
    dataset split v1 was drawn from. The file is append-only, so earlier rows
    keep their row IDs and appended rows continue the numbering. The file's
    label column is label version v1 and is never edited; the study's labels
    come from `build_processed_dataset`.
    """
    raw = pd.read_csv(dataset_csv)
    if raw_rows is not None:
        raw = raw.iloc[:raw_rows]
    processed = raw[[RAW_TEXT_COL, RAW_LABEL_COL]].copy()
    processed["text"] = processed[RAW_TEXT_COL].apply(clean_text)
    processed["label"] = processed[RAW_LABEL_COL].apply(normalize_label)

    keep = ~(processed["text"].eq("") | processed["label"].isna())
    processed = processed.loc[keep].reset_index(drop=True)
    processed["label"] = processed["label"].astype(int)
    processed["row_id"] = [f"ex_{i:06d}" for i in range(len(processed))]
    processed["text_hash"] = processed["text"].apply(sha256_text)

    return processed[["row_id", "text", "label", "text_hash"]]


def apply_label_version(file_rows, labels_csv=STUDY_LABELS_CSV, version=LABEL_VERSION):
    """Replace the file's labels with a label version's, after checking the two fit.

    The label file must list exactly the file's rows, in order. Its `label_v1`
    must be the file's own label wherever a row has one, and a row with no v1
    label (a post first labelled by the revision) must carry the file's label
    as its revised one. Anything else means the label file belongs to another
    dataset, and is refused.
    """
    labels = pd.read_csv(labels_csv, dtype=str, keep_default_na=False)
    column = f"label_{version}"
    missing = [c for c in ("row_id", "label_v1", column) if c not in labels.columns]
    if missing:
        raise SplitProtocolError(f"{labels_csv}: missing column(s) {missing}")
    if labels["row_id"].tolist() != file_rows["row_id"].tolist():
        raise SplitProtocolError(
            f"{labels_csv} does not list the dataset's {len(file_rows)} rows once each, in order"
        )
    names = {"NON_EXTREMIST": 0, "EXTREMIST": 1}
    revised = labels[column].map(names)
    if revised.isna().any():
        raise SplitProtocolError(f"{labels_csv}: {int(revised.isna().sum())} row(s) have no {column} label")
    own = labels["label_v1"].map(names)
    file_label = file_rows["label"].reset_index(drop=True)
    has_v1 = own.notna()
    if (own[has_v1].astype(int) != file_label[has_v1]).any():
        raise SplitProtocolError(f"{labels_csv}: label_v1 is not the dataset file's own label")
    if (revised[~has_v1].astype(int) != file_label[~has_v1]).any():
        raise SplitProtocolError(
            f"{labels_csv}: a row with no v1 label does not carry the dataset file's label"
        )
    out = file_rows.reset_index(drop=True).copy()
    out["label"] = revised.astype(int).to_numpy()
    return out


def build_processed_dataset(dataset_csv=DATASET_CSV, labels_csv=STUDY_LABELS_CSV):
    """The study dataset, as notebook 00 builds it: every row, on the study's label version."""
    return apply_label_version(build_file_dataset(dataset_csv), labels_csv)


def _nested_stratified_split(frame):
    """70/15/15: peel off the training rows, then halve the rest. Stratified, seeded."""
    train_df, holdout_df = train_test_split(
        frame,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_SEED,
        stratify=frame["label"],
    )
    # The remaining 30% is halved: validation's share of the holdout is
    # 0.15 / (0.15 + 0.15) = 0.5, derived from the frozen constants rather
    # than hardcoded so the recipe reads as 70/15/15.
    validation_share = VALIDATION_SIZE / (VALIDATION_SIZE + TEST_SIZE)
    validation_df, test_df = train_test_split(
        holdout_df,
        train_size=validation_share,
        random_state=RANDOM_SEED,
        stratify=holdout_df["label"],
    )
    labelled = []
    for split_name, part in (("train", train_df), ("validation", validation_df), ("test", test_df)):
        part = part[["row_id", "label", "text_hash"]].copy()
        part["split"] = split_name
        labelled.append(part)
    return pd.concat(labelled, ignore_index=True).sort_values("row_id").reset_index(drop=True)


def reconstruct_v1_split(v1_rows=None, dataset_csv=DATASET_CSV):
    """Reproduce split v1: the first block of the file, stratified on the file's labels.

    Returns row_id, label (v1), text_hash, split. Refused unless the class
    counts are the frozen v1 counts.
    """
    if v1_rows is None:
        v1_rows = build_file_dataset(dataset_csv, raw_rows=DATASET_V1_RAW_ROWS)
    assignments = _nested_stratified_split(v1_rows)
    actual = split_counts(assignments)
    if len(assignments) != SPLIT_V1_ROW_COUNT or actual != SPLIT_V1_COUNTS:
        raise SplitProtocolError(
            f"split v1 is not reproduced: {len(assignments)} rows with counts {actual}, "
            f"frozen {SPLIT_V1_ROW_COUNT} rows with {SPLIT_V1_COUNTS}"
        )
    return assignments


def reconstruct_split_assignments(processed=None, v1_assignments=None):
    """Reproduce the frozen split v2 assignment.

    Rows of split v1 keep their v1 split; the other rows are dealt 70/15/15 by
    the same nested stratified recipe and seed, on their study labels. Returns
    a frame with columns row_id, label, text_hash, split, where `label` is the
    study label.
    """
    if processed is None:
        processed = build_processed_dataset()
    if v1_assignments is None:
        v1_assignments = reconstruct_v1_split()

    kept = processed.merge(
        v1_assignments[["row_id", "text_hash", "split"]], on="row_id", how="inner", suffixes=("", "_v1")
    )
    if len(kept) != len(v1_assignments) or (kept["text_hash"] != kept["text_hash_v1"]).any():
        raise SplitProtocolError("the dataset does not hold the rows of split v1 unchanged")
    kept = kept[["row_id", "label", "text_hash", "split"]]

    added = processed.loc[~processed["row_id"].isin(v1_assignments["row_id"])]
    dealt = _nested_stratified_split(added)
    assignments = pd.concat([kept, dealt], ignore_index=True)
    return assignments.sort_values("row_id").reset_index(drop=True)


def rows_moved_from_v1(assignments, v1_assignments=None):
    """How many rows of split v1 are missing from `assignments` or sit in another split."""
    if v1_assignments is None:
        v1_assignments = reconstruct_v1_split()
    joined = v1_assignments[["row_id", "split"]].merge(
        assignments[["row_id", "split"]], on="row_id", how="left", suffixes=("_v1", "")
    )
    return int((joined["split"] != joined["split_v1"]).sum())


def split_counts(assignments):
    """Return {split: (total, negatives, positives)} for a split assignment frame."""
    counts = {}
    for split_name, group in assignments.groupby("split"):
        value_counts = group["label"].value_counts()
        counts[split_name] = (
            int(len(group)),
            int(value_counts.get(0, 0)),
            int(value_counts.get(1, 0)),
        )
    return counts


def published_split_counts(distribution_csv=SPLIT_LABEL_DISTRIBUTION_CSV):
    """Read the authoritative per-split class counts from the foundation artifact."""
    distribution = pd.read_csv(distribution_csv)
    counts = {}
    for split_name, group in distribution.groupby("split"):
        by_label = dict(zip(group["label"], group["count"]))
        counts[split_name] = (
            int(group["split_count"].iloc[0]),
            int(by_label.get(0, 0)),
            int(by_label.get(1, 0)),
        )
    return counts


def verify_assignments(assignments):
    """Check a split assignment frame against the frozen protocol constants.

    Cross-checks against BOTH the hardcoded EXPECTED_SPLIT_COUNTS and the
    published foundation CSV when available, so a reconstruction is only trusted
    when two independent records agree. Returns (ok, list_of_problem_strings).
    """
    problems = []

    if len(assignments) != PROCESSED_ROW_COUNT:
        problems.append(
            f"row count {len(assignments)} != expected {PROCESSED_ROW_COUNT}"
        )
    if assignments["row_id"].duplicated().any():
        problems.append("duplicate row_id values present")
    moved = rows_moved_from_v1(assignments)
    if moved:
        problems.append(f"{moved} row(s) of split v1 are missing or no longer in their v1 split")

    actual = split_counts(assignments)
    for split_name, expected in EXPECTED_SPLIT_COUNTS.items():
        if split_name not in actual:
            problems.append(f"split '{split_name}' missing")
        elif actual[split_name] != expected:
            problems.append(
                f"split '{split_name}' counts {actual[split_name]} != expected {expected} "
                "(total, negative, positive)"
            )

    if SPLIT_LABEL_DISTRIBUTION_CSV.exists():
        published = published_split_counts()
        for split_name, expected in published.items():
            if actual.get(split_name) != expected:
                problems.append(
                    f"split '{split_name}' counts {actual.get(split_name)} disagree with "
                    f"published foundation counts {expected}"
                )

    return (not problems), problems
