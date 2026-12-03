# Splits folder

This folder contains the fixed train/validation/test split assignments for the dataset.

## Expected files

| File | Purpose |
|---|---|
| `split_assignments.csv` | Canonical split assignment file used by all model notebooks: `row_id`, `label` (label version v2), `text_hash`, `split`. |
| `split_assignments.PRE-REPAIR.csv` | The stale pre-2026-07-29 file, kept for provenance. Do not use it. |

## Current split version

```text
split_v2_keep_v1_extend_70_15_15_seed30
```

## Split policy

The split covers every row of `data/dataset.csv` (5,098 after cleaning), with the labels of label version v2 (`data/README.md`, "Label versions"). It has two parts:

* **Rows of split v1 stay where they were.** Split v1 (`split_v1_stratified_70_15_15_seed30`) was drawn from the file's first 3,000 rows (2,999 after cleaning), stratified on the file's own labels. `tools/split_protocol.py` still reproduces it from that block and checks it against the v1 class counts, and every one of those rows has the same split in v2. So no post that was training or validation data under v1 is test data now, and the 450 v1 test posts are a fixed subset of the v2 test split.
* **Rows added since are dealt 70/15/15** by the same nested stratified recipe and seed (30), stratified on their v2 labels: 1,469 train, 315 validation, 315 test.

| Split | Rows | Non-extremist | Extremist | Of which rows of split v1 |
|---|---:|---:|---:|---:|
| train | 3,568 | 2,617 | 951 | 2,099 |
| validation | 765 | 553 | 212 | 450 |
| test | 765 | 559 | 206 | 450 |

The class counts are on v2 labels. The rows of split v1 were stratified on v1 labels, so their class balance per split is no longer exactly equal; the table in `results_summary/foundation/split_origin_distribution.csv` has the counts by origin.

All model notebooks use the same split assignments, so each technique is trained, tuned and evaluated on the same posts.

Do not regenerate the split. A new assignment is a new split version, decided by the authors: v2 was created on 2026-12-03 when the dataset grew to 5,098 rows and its labels were revised. The results on split v1 are at git tag `results-labels-v1`.

## This file is a mirror, and it has been wrong before

`split_assignments.csv` mirrors the frozen split assignment; it is not the
authority for it. Until 2026-07-29 the committed mirror was a stale
pre-correction artifact that disagreed with the frozen assignment on **728
labels and 1420 split assignments**. Anyone replicating against it would have
gotten results that could not match the reported ones, with nothing obviously
wrong to point at.

Verify the mirror before trusting anything downstream: the toolkit's test
suite (`python3 -m pytest tools/tests/ -q`) reconstructs the assignment from
`data/dataset.csv` and `data/labels/labels_v2.csv`, and checks it against the
mirror row for row and against `results_summary/foundation/`. Notebook 00
does the same on Kaggle and stops if its reconstruction differs from the
mirror. `legacy_tools/repair_split_mirror.py` repaired the v1 mirror in 2026
and knows only split v1; do not run it.

## Before the dataset changes again

Split v2 pins the rows of split v1 and nothing else. The 2,099 rows it dealt
are one stratified draw over every row after the first 2,999, so appending a
single row to `data/dataset.csv` and dealing again would move several hundred
of them between train, validation and test. That cannot happen silently: an
appended row has no line in `labels_v2.csv`, so `build_processed_dataset()`
stops for every tool, and the row count and the mirror comparison would stop
it as well. A split v3 must therefore keep all 5,098 rows of split v2 in
their split, the way v2 keeps v1, and deal only the rows added after them.

## Test-set rule

The test split should be used only for final locked evaluation. Hyperparameter selection and threshold selection should use training and validation data only.
