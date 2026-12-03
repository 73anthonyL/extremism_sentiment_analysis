"""Data for the model search: the study dataset, its frozen split and the CV folds.

Everything is read through the repository's own protocol code
(`tools/split_protocol.py`, `tools/repo_paths.py`), so the loop trains on
exactly the rows, labels and split the rest of the repository uses. Nothing
here writes to those files.
"""

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import repo_paths  # noqa: E402
from split_protocol import build_processed_dataset  # noqa: E402

REQUIRED_SPLIT_PREFIX = "split_v2"
N_FOLDS = 5
BASE_SEED = repo_paths.RANDOM_SEED
NEAR_DUPLICATE_COSINE = 0.90
SPLITS = ("train", "validation", "test")


class DataError(RuntimeError):
    """The dataset or split is not the one the loop is allowed to run on."""


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_pin():
    """What the loop ran on: versions and file hashes. No text, no row ids."""
    pin = {
        "dataset_version": repo_paths.DATASET_VERSION,
        "split_version": repo_paths.SPLIT_VERSION,
        "dataset_sha256": file_sha256(repo_paths.DATASET_CSV),
        "split_sha256": file_sha256(repo_paths.SPLIT_ASSIGNMENTS_CSV),
    }
    labels_csv = getattr(repo_paths, "STUDY_LABELS_CSV", None)
    if labels_csv is not None and Path(labels_csv).exists():
        pin["label_version"] = str(getattr(repo_paths, "LABEL_VERSION", "unknown"))
        pin["labels_sha256"] = file_sha256(labels_csv)
    return pin


def _normalise(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def near_duplicate_groups(texts, threshold=NEAR_DUPLICATE_COSINE):
    """A group id per text: posts that are the same or nearly the same share one.

    Two posts are linked when their normalised texts are equal, or when the
    cosine similarity of their character 3-5-gram TF-IDF vectors reaches
    `threshold`. Groups are the connected components of those links, so a fold
    never trains on a near-copy of a post it is scored on.
    """
    normalised = [_normalise(t) for t in texts]
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(
        [n if n else "<empty>" for n in normalised]
    )
    similarity = (vectors @ vectors.T).tocsr()
    similarity.data = (similarity.data >= threshold).astype(np.int8)
    similarity.eliminate_zeros()
    _, component = connected_components(similarity, directed=False)
    # Empty normalised texts are all "<empty>" to the vectoriser; keep them apart.
    component = component.astype(np.int64)
    next_id = int(component.max()) + 1
    for i, n in enumerate(normalised):
        if not n:
            component[i] = next_id
            next_id += 1
    return component


def load(allow_other_split=False):
    """The study dataset with its split and near-duplicate group, one row per post.

    Columns: row_id, text, label, split, group. Refuses a split version other
    than v2 unless `allow_other_split` (smoke tests only), and refuses a split
    file that does not fit the dataset.
    """
    version = repo_paths.SPLIT_VERSION
    if not version.startswith(REQUIRED_SPLIT_PREFIX) and not allow_other_split:
        raise DataError(
            f"the checkout is on {version}; the model search runs on split v2 only. "
            "Merge the commit that adopts dataset v2 first (smoke tests pass --smoke)."
        )
    processed = build_processed_dataset()
    assignments = pd.read_csv(repo_paths.SPLIT_ASSIGNMENTS_CSV, dtype={"row_id": str})
    if len(assignments) != len(processed) or set(assignments["row_id"]) != set(processed["row_id"]):
        raise DataError(
            f"the split file lists {len(assignments)} rows and the dataset has {len(processed)}: "
            "they are not the same dataset version"
        )
    frame = processed.merge(
        assignments[["row_id", "split", "label"]].rename(columns={"label": "split_label"}),
        on="row_id",
        how="inner",
        validate="one_to_one",
    )
    if (frame["label"] != frame["split_label"]).any():
        raise DataError("the split file's labels are not the dataset's labels")
    for split, (total, negative, positive) in repo_paths.EXPECTED_SPLIT_COUNTS.items():
        part = frame[frame["split"] == split]
        actual = (len(part), int((part["label"] == 0).sum()), int((part["label"] == 1).sum()))
        if actual != (total, negative, positive):
            raise DataError(f"{split}: counts {actual} are not the frozen {(total, negative, positive)}")
    frame["group"] = near_duplicate_groups(frame["text"].tolist())
    return frame[["row_id", "text", "label", "split", "group"]].reset_index(drop=True)


def part(frame, split):
    if split not in SPLITS:
        raise DataError(f"unknown split {split!r}")
    return frame[frame["split"] == split].reset_index(drop=True)


def duplicate_report(frame):
    """Counts only: how many posts sit in a near-duplicate group, and across which splits."""
    sizes = frame.groupby("group")["row_id"].transform("size")
    train_groups = set(frame.loc[frame["split"] == "train", "group"])
    report = {
        "near_duplicate_cosine": NEAR_DUPLICATE_COSINE,
        "posts": int(len(frame)),
        "groups": int(frame["group"].nunique()),
        "posts_in_a_group_of_2_or_more": int((sizes > 1).sum()),
    }
    for split in ("validation", "test"):
        rows = frame[frame["split"] == split]
        report[f"{split}_posts_with_a_near_duplicate_in_train"] = int(rows["group"].isin(train_groups).sum())
    return report


def fold_ids(train, repeat):
    """Fold index (0..N_FOLDS-1) per training post for one repeat.

    Stratified on the label and grouped on near-duplicates. The same (repeat)
    always gives the same folds, so every candidate is scored on identical
    partitions and their out-of-fold predictions can be compared post by post
    and stacked.
    """
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=BASE_SEED + repeat)
    folds = np.full(len(train), -1, dtype=np.int64)
    for k, (_, held_out) in enumerate(splitter.split(train["text"], train["label"], train["group"])):
        folds[held_out] = k
    if (folds < 0).any():
        raise DataError("a training post was left out of every fold")
    return folds
