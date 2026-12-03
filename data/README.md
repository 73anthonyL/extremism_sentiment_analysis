# Data folder

This folder contains the source data files used by the repository notebooks.

## Expected files

| File | Purpose |
|---|---|
| `dataset.csv` | Main dataset used for binary extremist/non-extremist text classification. Rows 1 to 3,000 are the dataset the frozen split was drawn from; rows 3,001 to 5,001 were added on 2026-12-02 and are in no split (see below). |
| `extremism_lexicon.txt` | Supporting lexicon file for inspection or exploratory analysis. |
| `expansion/pool_v1_manifest.json` | Text-free record of the candidate pool drawn for extending the dataset. |
| `expansion/pool_v1_labels.csv` | Text-free record of every label given on that pool: candidate, the row it became (`row_id`, empty for an unusable post), source row and source label, annotator (`A1`, `A2`), label, flag. |
| `expansion/pool_v1_ingest.json` | Text-free summary of the ingest: counts per annotator and status, and the file hash before and after the append. |

## Handling rules

- Do not overwrite `dataset.csv` casually.
- Any dataset change that adds rows, removes rows, changes labels, or changes source text should be treated as a new dataset version.
- If the dataset changes, re-run `notebooks/00_create_dataset_and_splits.ipynb` and update the foundation artifacts.
- Keep the fixed split assignments in `splits/split_assignments.csv` aligned with the dataset version.

## Rows and the frozen split

`dataset.csv` is append-only. Its first 3,000 rows (2,999 after cleaning,
`ex_000000` to `ex_002998`) are the dataset every committed result was
computed on, and the frozen split is drawn from them alone:
`tools/split_protocol.py` reads only that block (`DATASET_V1_RAW_ROWS` in
`tools/repo_paths.py`), so rows appended after it cannot move a row between
splits, and a test proves it. `build_processed_dataset(raw_rows=None)` reads
the whole file; the appended rows continue the numbering.

Rows 3,001 to 5,001 (`ex_002999` to `ex_004999`, 345 extremist and 1,656
non-extremist) are the labelled posts of expansion pool `pool_v1`. They are in
no split: no committed model was trained, tuned or evaluated on them, and no
committed number includes them. Giving them a role (a second evaluation set, a
new split version, or both) is a protocol decision that has not been made. The
notebooks read the Kaggle copy of the dataset, which still holds the first
3,000 rows only.

## Extending the dataset

`tools/label_pool.py` draws further unlabelled posts for the authors to label
and turns their labels back into rows in `dataset.csv`'s format. The tool
never writes to `dataset.csv` or the split; the rows it produced for `pool_v1`
were appended by hand on 2026-12-02 (see "Appended" below).

**Source.** The Kaggle dataset
`waalbannyantudre/hate-speech-detection-curated-dataset` (CC BY 4.0), file
`HateSpeechDataset.csv`, 440,906 rows. 2,782 of the 3,000 rows of
`dataset.csv` occur in it verbatim, all before source row 100,000; the other
218 do not occur in it. Its text is already in the form `dataset.csv` uses
(lowercase a-z words, single spaces): the normaliser changed none of its rows.
From about row 143,000 on, the source is long discussion-page comments rather
than short posts, so the draw stops there.

**Draw.** `label_pool.py select` drops every text already in `dataset.csv` or
repeated in the source, keeps word counts inside the dataset's 1st to 99th
percentile, stratifies on source label and word-count bin in the proportions
of the existing rows, drops any candidate whose character n-gram TF-IDF cosine
to an existing row or an earlier candidate reaches 0.5, and shuffles. The
tool's docstring states each rule; `expansion/pool_v1_manifest.json` records
this draw (source hash, parameters, seed, the count left after each rule, the
stratum targets). It carries no text. The pool itself (2,400 candidates for
2,000 wanted rows) holds text and stays under `external/labelling/`.

```bash
python3 tools/label_pool.py select --source <path>/HateSpeechDataset.csv --frame-end 143000
```

The same command on the same source file and `dataset.csv` reproduces the
pool; its `pool_id` must equal the manifest's.

**Labelling.** `tools/labelling_page/index.html` is the page the annotators
use, published with the pool's `candidates.json` and `pool_meta.json` beside
it. The source's own hate label is not shown. Each post is labelled once:
the annotators work from opposite ends of the shuffled pool, and a post one
of them has labelled leaves the other's queue, so the new rows carry no
inter-annotator agreement figure. The page can be switched to double
annotation (an agreement set every annotator labels, then second opinions)
with the two constants at the top of its script. Labels are E (extremist),
N (non-extremist) or S (unusable).

**Ingest.** The page exports `candidate_id, annotator, label, flag, pool_id`,
with no text.

```bash
python3 tools/label_pool.py ingest --labels <export>.csv
```

writes `new_rows.csv` (the first 2,000 resolved posts in pool order),
`disagreements.csv` and `agreement.json` (counts, raw agreement, Cohen's
kappa) under `external/labelling/pool_v1/ingest/`. A post resolves when its
annotators agree or a final label was set for it on the page.

**Appended (2026-12-02).** Two annotators labelled 2,106 of the 2,400
candidates, one from each end of the pool and no post twice: A1 gave 119 E,
887 N and 100 S on candidates c0001 to c1106, A2 gave 226 E, 769 N and 5 S on
c1401 to c2400. 145 posts carry a flag. The labels were read from the
labelling page's shared store and written out in the page's export format.
All 2,001 posts with an E or N label were kept (`ingest --target 2001`, one
more than the 2,000 planned) and appended to `dataset.csv` in pool order.
`expansion/pool_v1_labels.csv` records each label and
`expansion/pool_v1_ingest.json` the counts and file hashes. Because each post
has one label, there is no agreement figure for these rows, and the two
annotators' label rates differ (11.8% against 22.7% extremist; 9.0% against
0.5% unusable) on what are two random halves of one pool.

To reproduce the draw or the ingest, run the tool against the first 3,000
rows of `dataset.csv` (the file at commit `5b1bc5c6`, sha256 `ea585a13...`
in the manifest): against the current file, `select` would exclude the
appended posts and `ingest` refuses a pool whose candidates are already rows.

## Notes

The dataset is used for research replication and controlled model comparison. It should not be used as a production moderation dataset without substantial external validation, domain review, bias analysis, and human oversight.
