# Data folder

This folder contains the source data files used by the repository notebooks.

## Expected files

| File | Purpose |
|---|---|
| `dataset.csv` | Main dataset used for binary extremist/non-extremist text classification. |
| `extremism_lexicon.txt` | Supporting lexicon file for inspection or exploratory analysis. |
| `expansion/pool_v1_manifest.json` | Text-free record of the candidate pool drawn for extending the dataset. |

## Handling rules

- Do not overwrite `dataset.csv` casually.
- Any dataset change that adds rows, removes rows, changes labels, or changes source text should be treated as a new dataset version.
- If the dataset changes, re-run `notebooks/00_create_dataset_and_splits.ipynb` and update the foundation artifacts.
- Keep the fixed split assignments in `splits/split_assignments.csv` aligned with the dataset version.

## Extending the dataset

`tools/label_pool.py` draws further unlabelled posts for the authors to label
and turns their labels back into rows in `dataset.csv`'s format. Nothing in
this section changes `dataset.csv` or the split: appending the new rows makes
a new dataset version (see the handling rules above) and is done separately.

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

## Notes

The dataset is used for research replication and controlled model comparison. It should not be used as a production moderation dataset without substantial external validation, domain review, bias analysis, and human oversight.
