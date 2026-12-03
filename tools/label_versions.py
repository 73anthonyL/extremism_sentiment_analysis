#!/usr/bin/env python3
"""Label versions: revised labels for data/dataset.csv, kept beside it.

A row of `data/dataset.csv` is never edited. `Extremism_Label` there is the
label the row entered the file with, and split v1, whose rows keep their split
in every later split version, is a stratified draw on the first 3,000 of those
labels: changing one in place would deal a different split and detach every
committed result from its data. A revision of
the labels is therefore a separate, text-free file in `data/labels/`, keyed by
`row_id`:

    labels_v2.csv         row_id, part, label_v1, label_v2, changed, basis
    case_rulings_v1.json  the rulings the revision applies, and for each case
                          the labels it can justify

    part      original           the rows of split v1 (the first 2,999)
              <pool>             rows added from a labelling pool
              <pool>_unusable    posts an annotator marked unusable, labelled
                                 by the revision and appended as rows
    label_v1  the label before the revision (UNUSABLE for the last part)
    label_v2  the label after it
    changed   1 when the two differ
    basis     for a changed row, the ruling that decided the new label

`check` refuses a file that does not cover the dataset row for row, whose
`label_v1` is not the dataset's own label, or whose change is not one its
basis can justify. `export` writes the dataset with one version's labels; that
file holds text, so it is only ever written under `external/`.

USAGE
-----
python3 tools/label_versions.py check
python3 tools/label_versions.py summary
python3 tools/label_versions.py export --version v2 --out external/relabel/dataset_labels_v2.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from repo_paths import DATA_DIR, DATASET_CSV, EXTERNAL_DIR, SPLIT_ASSIGNMENTS_CSV
from split_protocol import RAW_LABEL_COL, RAW_TEXT_COL, build_file_dataset

LABELS_DIR = DATA_DIR / "labels"
LABELS_V2_CSV = LABELS_DIR / "labels_v2.csv"
RULINGS_JSON = LABELS_DIR / "case_rulings_v1.json"
EXPANSION_DIR = DATA_DIR / "expansion"

COLUMNS = ["row_id", "part", "label_v1", "label_v2", "changed", "basis"]
EXTREMIST, NON_EXTREMIST, UNUSABLE = "EXTREMIST", "NON_EXTREMIST", "UNUSABLE"
LABEL_NAME = {1: EXTREMIST, 0: NON_EXTREMIST}
LABEL_LETTER = {EXTREMIST: "E", NON_EXTREMIST: "N"}
ORIGINAL_PART = "original"
# An expansion record written by a revision, not by an annotator, names it here.
REVISION_ANNOTATOR_PREFIX = "rulings_"


class LabelVersionError(Exception):
    """The label file cannot be used as it stands."""


def expected_rows(dataset_csv=DATASET_CSV, expansion_dir=EXPANSION_DIR):
    """Every dataset row with its own label, its part and whether a revision first labelled it."""
    rows = build_file_dataset(dataset_csv)[["row_id", "text", "label"]].copy()
    rows["part"] = ORIGINAL_PART
    rows["first_labelled_by_revision"] = False
    for path in sorted(Path(expansion_dir).glob("*_labels.csv")):
        records = pd.read_csv(path, dtype=str, keep_default_na=False)
        records = records[records["row_id"] != ""]
        index = rows.index[rows["row_id"].isin(records["row_id"])]
        rows.loc[index, "part"] = path.stem.removesuffix("_labels")
        by_revision = set(records.loc[records["annotator"].str.startswith(REVISION_ANNOTATOR_PREFIX), "row_id"])
        rows.loc[rows["row_id"].isin(by_revision), "first_labelled_by_revision"] = True
    return rows


def _basis_entries(rulings_json):
    rulings = json.loads(Path(rulings_json).read_text())
    return {code: entry for section in ("cases", "other_bases") for code, entry in rulings.get(section, {}).items()}


def allowed_labels(rulings_json=RULINGS_JSON):
    """{basis code: set of label letters that basis can justify}."""
    return {code: set(entry.get("allows", [])) for code, entry in _basis_entries(rulings_json).items()}


def first_label_only(rulings_json=RULINGS_JSON):
    """Bases that may label a post for the first time but never change an annotator's label."""
    return {code for code, entry in _basis_entries(rulings_json).items() if entry.get("first_label_only")}


def problems(labels_csv=LABELS_V2_CSV, rulings_json=RULINGS_JSON, dataset_csv=DATASET_CSV,
             expansion_dir=EXPANSION_DIR):
    """Every reason the label file cannot be trusted; an empty list when it can."""
    frame = pd.read_csv(labels_csv, dtype=str, keep_default_na=False)
    if list(frame.columns) != COLUMNS:
        return [f"columns are {list(frame.columns)}, expected {COLUMNS}"]
    rows = expected_rows(dataset_csv, expansion_dir)
    if frame["row_id"].tolist() != rows["row_id"].tolist():
        missing = sorted(set(rows["row_id"]) - set(frame["row_id"]))
        extra = sorted(set(frame["row_id"]) - set(rows["row_id"]))
        return [f"the file does not list the dataset's rows once each, in order "
                f"({len(frame)} lines for {len(rows)} rows; {len(missing)} missing, {len(extra)} unknown, "
                f"{int(frame['row_id'].duplicated().sum())} repeated)"]

    found = []
    own = rows["label"].map(LABEL_NAME)
    wrong_part = frame["part"].to_numpy() != rows["part"].to_numpy()
    if wrong_part.any():
        found.append(f"{int(wrong_part.sum())} rows carry a part other than the one the dataset records give "
                     f"(first: {frame.loc[wrong_part, 'row_id'].iloc[0]})")
    bad_v2 = ~frame["label_v2"].isin([EXTREMIST, NON_EXTREMIST])
    if bad_v2.any():
        found.append(f"{int(bad_v2.sum())} rows have a label_v2 that is not {EXTREMIST} or {NON_EXTREMIST}")

    revision_first = rows["first_labelled_by_revision"].to_numpy()
    expected_v1 = own.where(~revision_first, UNUSABLE)
    wrong_v1 = frame["label_v1"].to_numpy() != expected_v1.to_numpy()
    if wrong_v1.any():
        found.append(f"{int(wrong_v1.sum())} rows have a label_v1 that is not the label before the revision "
                     f"(first: {frame.loc[wrong_v1, 'row_id'].iloc[0]})")
    # A row the revision labelled first entered the dataset with that label.
    entered_differently = revision_first & (frame["label_v2"].to_numpy() != own.to_numpy())
    if entered_differently.any():
        found.append(f"{int(entered_differently.sum())} rows first labelled by the revision carry another "
                     f"label in the dataset")

    is_changed = frame["label_v1"] != frame["label_v2"]
    wrong_flag = frame["changed"] != is_changed.map({True: "1", False: "0"})
    if wrong_flag.any():
        found.append(f"{int(wrong_flag.sum())} rows have a `changed` flag that disagrees with their two labels")
    stray_basis = ~is_changed & (frame["basis"] != "")
    if stray_basis.any():
        found.append(f"{int(stray_basis.sum())} unchanged rows carry a basis")

    allowed = allowed_labels(rulings_json)
    never_overrides = first_label_only(rulings_json)
    changed_rows = frame.loc[is_changed, ["row_id", "label_v1", "label_v2", "basis"]]
    for row_id, before, label, basis in changed_rows.itertuples(index=False):
        if basis not in allowed:
            found.append(f"{row_id}: changed with basis {basis!r}, which is not a ruling")
        elif LABEL_LETTER.get(label) not in allowed[basis]:
            found.append(f"{row_id}: changed to {label} on basis {basis}, which only justifies "
                         f"{sorted(allowed[basis])}")
        elif basis in never_overrides and before != UNUSABLE:
            found.append(f"{row_id}: an annotator's label was changed on basis {basis}, which no ruling covers")
    return found


def load_labels(version="v2", labels_csv=LABELS_V2_CSV):
    """row_id, label (0/1), part for one label version.

    `v1` is the label each row had before the revision; posts the revision
    labelled first have none and are left out. `v2` covers every row.
    """
    frame = pd.read_csv(labels_csv, dtype=str, keep_default_na=False)
    column = {"v1": "label_v1", "v2": "label_v2"}.get(version)
    if column is None:
        raise LabelVersionError(f"unknown label version {version!r}; known: v1, v2")
    frame = frame[frame[column] != UNUSABLE]
    labels = frame[column].map({EXTREMIST: 1, NON_EXTREMIST: 0})
    if labels.isna().any():
        raise LabelVersionError(f"{labels_csv} has labels that are neither {EXTREMIST} nor {NON_EXTREMIST}")
    return pd.DataFrame({"row_id": frame["row_id"], "label": labels.astype(int), "part": frame["part"]}
                        ).reset_index(drop=True)


def export(version, out_path, labels_csv=LABELS_V2_CSV, dataset_csv=DATASET_CSV, external_dir=EXTERNAL_DIR):
    """Write the dataset with one version's labels. The file holds text: external/ only."""
    out_path = Path(out_path).resolve()
    if Path(external_dir).resolve() not in out_path.parents:
        raise LabelVersionError(f"{out_path} is outside {external_dir}: a file with dataset text is "
                                "written under external/ only and never committed")
    labels = load_labels(version, labels_csv)
    rows = build_file_dataset(dataset_csv)[["row_id", "text"]]
    merged = labels.merge(rows, on="row_id", how="left", validate="one_to_one")
    if merged["text"].isna().any():
        raise LabelVersionError("the label file names rows the dataset does not have; run `check`")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({RAW_TEXT_COL: merged["text"], RAW_LABEL_COL: merged["label"].map(LABEL_NAME),
                  "row_id": merged["row_id"], "part": merged["part"]}).to_csv(out_path, index=False)
    return out_path, len(merged)


def summary(labels_csv=LABELS_V2_CSV):
    """Text-free counts: label transitions per part, and per split for the original rows."""
    frame = pd.read_csv(labels_csv, dtype=str, keep_default_na=False)
    frame["transition"] = frame["label_v1"] + " -> " + frame["label_v2"]
    lines = [frame.groupby(["part", "transition"]).size().to_string(), ""]
    if SPLIT_ASSIGNMENTS_CSV.exists():
        split = pd.read_csv(SPLIT_ASSIGNMENTS_CSV, dtype=str)[["row_id", "split"]]
        original = frame.merge(split, on="row_id", how="inner")
        lines += [original.groupby(["split", "transition"]).size().to_string(), ""]
    changed = frame[frame["changed"] == "1"]
    lines.append(changed.groupby(["basis", "label_v2"]).size().to_string())
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Label versions: revised labels for data/dataset.csv.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="verify data/labels/labels_v2.csv against the dataset and the rulings")
    sub.add_parser("summary", help="print text-free counts of what the revision changed")
    p = sub.add_parser("export", help="write the dataset with one version's labels under external/")
    p.add_argument("--version", default="v2", choices=["v1", "v2"])
    p.add_argument("--out", required=True)
    args = parser.parse_args()

    try:
        if args.command == "check":
            found = problems()
            for problem in found:
                print("PROBLEM", problem)
            print("label versions:", "FAILED" if found else "ok")
            return 1 if found else 0
        if args.command == "summary":
            print(summary())
            return 0
        path, count = export(args.version, args.out)
        print(f"wrote {count} rows with {args.version} labels to {path}")
        return 0
    except LabelVersionError as error:
        print(f"refused: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
