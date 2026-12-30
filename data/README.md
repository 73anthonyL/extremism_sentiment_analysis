# Data folder

This folder contains the source data files used by the repository notebooks.

## Expected files

| File | Purpose |
|---|---|
| `dataset.csv` | Main dataset used for binary extremist/non-extremist text classification. Rows 1 to 3,000 are the dataset the frozen split was drawn from; rows 3,001 to 5,099 were added later (see below). The label column holds label version v1 and is never edited (see "Label versions"). |
| `extremism_lexicon.txt` | Supporting lexicon file for inspection or exploratory analysis. |
| `expansion/pool_v1_manifest.json` | Text-free record of the candidate pool drawn for extending the dataset. |
| `expansion/pool_v1_labels.csv` | Text-free record of every label given on that pool: candidate, the row it became (`row_id`, empty for an unusable post), source row and source label, annotator (`A1`, `A2`), label, flag. |
| `expansion/pool_v1_ingest.json` | Text-free summary of the ingest: counts per annotator and status, and the file hash before and after the append. |
| `expansion/pool_v1_unusable_labels.csv` | Text-free record, in the same columns, of the 98 `pool_v1` posts first marked unusable that the label revision labelled and appended (annotator `rulings_v1`). |
| `labels/case_rulings_v1.json` | The annotators' joint rulings on 38 disputed case types: each case, its ruling, and the labels it can justify. No text. |
| `labels/labels_v2.csv` | The study's labels, label version v2: one line per row with its v1 label, its v2 label, whether it changed and the ruling the change rests on. No text. |
| `labels/labels_v2_record.json` | How v2 was made, and its counts by part, by frozen split and by ruling. |
| `agreement/sample_v1.csv` | The 620 posts of the agreement study (WP13): practice, test-split and `pool_v1` posts by id, with their block. Drawn once; never redraw it. No text. |
| `agreement/labels_v1.csv` | Written by `tools/agreement_study.py score` when both annotators have submitted: each label, the settled label and the rule behind it. No text. |
| `llm/examples_v1.csv` | The 36 labelled training posts shown to the language models in WP12, by id. No text. |
| `llm/predictions_v1/<model>__<run>.csv` | Written by `tools/llm_study.py collect`: one line per post with the model's label, stated probability and rule. No text. |

## Handling rules

- Do not overwrite `dataset.csv` casually.
- Never edit a label in `dataset.csv`. A revised label goes in a label version under `labels/`.
- Any dataset change that adds rows, removes rows, changes labels, or changes source text is a new dataset version, with a new split version and a rerun of every notebook. Dataset v2 (2026-12-03) is the current one.
- Keep the fixed split assignments in `splits/split_assignments.csv` aligned with the dataset version.

## Rows and the frozen split

The study dataset, dataset v2 (`extremism_dataset_clean_v2`), is every row of
`dataset.csv` (5,099 raw rows, 5,098 after cleaning, `ex_000000` to
`ex_005097`) with the labels of label version v2 (see "Label versions"): 1,369
extremist and 3,729 non-extremist. `tools/split_protocol.py::build_processed_dataset`
builds it, and notebook 00 builds the same thing on Kaggle.

`dataset.csv` is append-only, and it came together in three blocks:

| Rows (cleaned) | Row ids | What they are |
|---|---|---|
| 1 to 2,999 | `ex_000000` to `ex_002998` | The original dataset. Split v1, and every result before 2026-12-03, used these rows alone with the file's own labels. |
| 3,000 to 5,000 | `ex_002999` to `ex_004999` | The 2,001 posts of expansion pool `pool_v1` the annotators labelled extremist or non-extremist, appended on 2026-12-02. |
| 5,001 to 5,098 | `ex_005000` to `ex_005097` | 98 `pool_v1` posts an annotator had marked unusable. The annotators later ruled that a short or garbled post is labelled on what can be read, and the label revision labelled these; 7 more stayed unusable and are not rows. They have no v1 label. |

The frozen split, split v2, covers all of them. It leaves every row of split
v1 in its v1 split and deals the 2,099 later rows 70/15/15 with the same
stratified recipe and seed: 3,568 train, 765 validation, 765 test
(`splits/README.md`). `tools/split_protocol.py` reproduces split v1 from the
first 3,000 raw rows and the file's own labels (`DATASET_V1_RAW_ROWS` in
`tools/repo_paths.py`), so appending rows cannot move one of those rows, and
a test proves it. The results computed on split v1 are at git tag
`results-labels-v1`.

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

## Label versions

A row's label in `dataset.csv` is the label it entered the file with. That is
label version **v1**, and every committed result was computed on it. On
2026-12-03 (UTC) the two annotators ruled together on 38 disputed case types
(`labels/case_rulings_v1.json`), and every label was re-read against those
rulings. The outcome is label version **v2**. It is kept beside the data, not
written into it:

- The frozen split is a stratified draw on the labels of the first 3,000
  rows. Editing one of those labels would deal a different split and detach
  every committed result from its rows. So `Extremism_Label` is never edited,
  and `tools/tests/test_label_versions.py` checks that v1 still equals the
  split's own labels.
- `labels/labels_v2.csv` has one line per row, in row order: `row_id`, `part`,
  `label_v1`, `label_v2`, `changed` (1 or 0) and `basis`, the code of the
  ruling a change rests on. `part` says where the row came from: `original`
  (the first 2,999 rows, labelled before this study's annotation),
  `pool_v1` (the 2,001 rows the annotators labelled) or `pool_v1_unusable`
  (the 98 posts first labelled by the revision, whose `label_v1` is
  `UNUSABLE`).

| Part | Rows | Extremist to non-extremist | Non-extremist to extremist | Unchanged |
|---|---:|---:|---:|---:|
| `original` | 2,999 | 251 | 37 | 2,711 |
| `pool_v1` | 2,001 | 33 | 122 | 1,846 |
| `pool_v1_unusable` | 98 | first label: 78 non-extremist | first label: 20 extremist | |

Under v2 the file holds 1,369 extremist and 3,729 non-extremist rows (v1:
1,474 and 3,526 on 5,000 rows). In the frozen split the change touches 217 of
2,099 training rows, 33 of 450 validation rows and 38 of 450 test rows (35 of
the 38 from extremist to non-extremist). `labels/labels_v2_record.json` has
every count, including the changes per ruling.

**How v2 was made.** The posts were read against the rulings three times by
language models (the record names them), the first two reads without seeing
the existing label. The first read covered all 5,105 posts (5,000 rows and
105 posts marked unusable). The second, independent read covered 1,476 of
them: the 707 the first read would change, the 105 unusable posts, 214 the
first reader was unsure of and 450 random controls. It gave the first read's
label on 646 of the 707 and on 447 of the 450 controls. A third read then
went through every change the two reads agreed on and every post they
differed on. A label changed only when

1. both reads gave the same new label,
2. one of them named a ruling that can justify that label (a ruling of
   "non-extremist" cannot make a row extremist, and "nothing the rulings
   cover" cannot overturn an annotator), and
3. the third read did not overrule it.

Otherwise the existing label stands: on 75 rows both reads would change but
no ruling covers, on 121 rows the third read overruled, and on 116 rows where
the two reads differed. The third read set the label itself on 6 posts.
`tools/label_versions.py check` refuses a label file that breaks rule 2,
rewrites a v1 label, misses a row or carries any other column.

**The annotators checked every changed label.** On 2026-12-03 the two
annotators reported that they had read each of the 541 labels the revision
changed or assigned for the first time (443 changed labels and 98 posts first
marked unusable) and kept all of them, so `labels_v2.csv` is as the three
reads left it; `labels_v2_record.json` records this under
`annotator_review`. The check was of the changed labels, not of the 4,557
labels the revision left alone: the 312 rows above, where a read proposed a
change that was not made, keep the annotators' first label without a second
look. The repository holds the annotators' statement, not a per-row record of
the check. The files such a check reads hold text and are under
`external/relabel/case_rulings_v1/` (not committed): `review/changed_rows.csv`,
`review/kept_but_questioned.csv` (the 312 rows) and `review/left_unusable.csv`.

**Using a version.**

```bash
python3 tools/label_versions.py check      # the label file against the dataset and the rulings
python3 tools/label_versions.py summary    # counts by part, split and ruling
python3 tools/label_versions.py export --version v2 --out external/relabel/dataset_labels_v2.csv
```

`label_versions.load_labels("v1" | "v2")` returns `row_id, label` for code.
`export` writes a CSV in `dataset.csv`'s format with the chosen labels; it
holds text, so it only writes under `external/`.

**v2 is the study's label version.** On 2026-12-03 the authors adopted it,
after checking every changed label, together with dataset v2 and split v2
above. Every notebook was rerun on them, and every committed result is on
v2 labels. The results on v1 labels and split v1 are at git tag
`results-labels-v1`.

**The state before the revision.** Tag `labels-before-case-rulings` is the
repository before it. The first 5,001 lines of `dataset.csv` are byte for
byte the file at that tag (sha256 `d36479e9...`, in the record), and
`label_v1` repeats every earlier label.

## Notes

The dataset is used for research replication and controlled model comparison. It should not be used as a production moderation dataset without substantial external validation, domain review, bias analysis, and human oversight.
