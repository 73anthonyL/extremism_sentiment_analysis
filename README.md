# Social Media Extremism Detection

This repository contains a reproducible NLP research project for binary classification of social-media text as extremist or non-extremist. It includes a curated dataset, fixed train/validation/test splits, classical machine-learning baselines, embedding-based experiments, a transformer fine-tuning experiment, standardized result summaries, and interpretability-oriented analysis artifacts.

The repository is public so that the research process can be reviewed, replicated, and evaluated. It is not intended to be a production moderation system, a general-purpose software package, or a community-maintained open-source project.

> Responsible-use note: The models in this repository should not be used to make automated decisions about people, accounts, posts, or communities. Extremism detection is a high-stakes task with serious false-positive and false-negative risks. Any applied use would require domain-expert review, bias evaluation, privacy review, and human oversight.

## Project status

This is an active research repository maintained by the project authors. The current version contains the dataset foundation, fixed split assignments, a verification toolkit, and nine model families whose results are registered in the controlled comparison:

* Logistic Regression with word-level TF-IDF features.
* Calibrated Linear SVM with word-level TF-IDF features.
* Single-Layer Perceptron with word-level TF-IDF features.
* Calibrated Linear SVM with character-level TF-IDF features.
* Calibrated Linear SVM with combined word + character TF-IDF features.
* Logistic Regression with FastText document embeddings.
* Twitter-RoBERTa transformer fine-tuning.
* RoBERTa-base transformer fine-tuning, the same recipe without social-media pretraining (the control for the row above).
* Heterogeneous multi-checkpoint logit-pooled transformer ensemble.

Three further transformer-ensemble notebooks (`08`, `09`, `10`) exist but are **not** part of the controlled comparison. Two ran and reported test numbers without leaving a derivable result folder; one was never run. The section [Transformer ensemble notebooks](#transformer-ensemble-notebooks) records where each one stands.

**All notebooks follow one template.** Each model notebook loads one shared helper (`tools/notebook_kit.py`), selects its threshold by one rule, explains its model with one attribution method, and writes its outputs in one layout. Notebooks `00` to `07`, `11` and `12` have been run on Kaggle on dataset v2 in that form and are committed with their cell outputs, and every number in this README comes from those runs. Notebook `14`, a zero-shot LLM audited outside the comparison, ran on the same dataset (test accuracy 0.774, below every trained model; `docs/RESEARCH_PLAN.md`, WP10). Notebook `13` (layer-wise probes, WP9) ran on the same dataset: the label is linearly decodable from the first layer on, and removing the final-layer identity direction changes no prediction (`docs/RESEARCH_PLAN.md`, WP9). Notebooks `08`, `09` and `10` are primed but not rerun, as closed lines. `notebooks/README.md` describes the template and how to run a notebook.

The main research finding so far is that the classical TF-IDF and static-embedding approaches cluster in a narrow range (633 to 658 of 765 test rows correct), while the three contextual transformer techniques have the highest held-out test accuracy: the fine-tuned RoBERTa-base (672 of 765), the fine-tuned Twitter-RoBERTa (677 of 765) and the logit-pooled ensemble of heterogeneous checkpoints (694 of 765). This is consistent with the hypothesis that extremist-text classification benefits from context-aware representations that preserve word order, stance, negation, and social-media phrasing.

A second finding is methodological, and it constrains how the first one may be stated: the test split is 765 rows, so detecting a difference at McNemar exact significance requires roughly +2.5 accuracy points, about 19 rows, before any correction for the 36 pairs compared. After Holm correction 11 of the 36 pairs are distinguishable: the ensemble against each of the six classical baselines (36 to 61 rows), the fine-tuned Twitter-RoBERTa against three of them and the fine-tuned RoBERTa-base against two (`results_summary/rq/rq1_mcnemar_pairs.csv`). The gaps *among* the classical baselines (at most 25 rows) and *among* the three transformer techniques (5, 17 and 22 rows) are not distinguishable after correction, and no amount of decimal places changes that. `INCONCLUSIVE` is therefore a first-class, publishable outcome here, and a higher accuracy number is not by itself evidence of a better model.

## Research motivation

Most online safety NLP work focuses on toxicity, hate speech, or general harmful-content classification. Violent extremist text can overlap with those categories, but it is not identical to them. It may involve ideological framing, support for violence, coded language, or contextual references that are not captured well by surface-level offensiveness alone.

This project treats extremist-content detection as a distinct text-classification problem. The research goals are to:

1. Build a transparent baseline suite for extremist versus non-extremist classification.
2. Use fixed splits and standardized metrics so model comparisons are meaningful.
3. Compare classical machine-learning, neural, embedding-based, and transformer-informed approaches under the same evaluation protocol.
4. Use interpretable feature-attribution methods to inspect what models learn and where they fail.
5. Document the dataset, methodology, and limitations clearly enough for replication.

## Project links

* GitHub repository: <https://github.com/73anthonyL/extremism_sentiment_analysis>
* Kaggle dataset: <https://www.kaggle.com/datasets/adityasureshgithub/digital-extremism-detection-curated-dataset>
* Kaggle competition: <https://www.kaggle.com/competitions/social-media-extremism-detection-challenge>
* Curated SHAP gallery: <https://73anthonyl.github.io/curated-shap-gallery/>

## Kaggle competition

The Social Media Extremism Detection Challenge on Kaggle is treated as an external research reference for the same binary classification task. Competition results should not be mixed directly with the controlled results in this repository unless they are rerun under the same fixed split and metric protocol.

## Repository structure

```text
extremism_sentiment_analysis/
├── data/
│   ├── dataset.csv
│   ├── extremism_lexicon.txt
│   └── lexicons/             # word lists for RQ2 and RQ4: framing, identity terms, slurs
├── notebooks/
│   ├── README.md                 # the template and how to run a notebook
│   ├── 00_create_dataset_and_splits.ipynb
│   ├── 01_LOG-REG_TF-IDF.ipynb
│   ├── 02_LIN-SVM_TF-IDF.ipynb
│   ├── 03_SLP_TF-IDF.ipynb
│   ├── 04_CHAR-TF-IDF_LIN-SVM.ipynb
│   ├── 05_WORD-CHAR-TF-IDF_LIN-SVM.ipynb
│   ├── 06_FASTTEXT-EMB_LOG-REG.ipynb
│   ├── 07_TWITTER-ROBERTA_FINE-TUNE.ipynb
│   ├── 08_TWITTER-ROBERTA_SEED-ENSEMBLE.ipynb       # closed line
│   ├── 09_MULTI-CHECKPOINT_LOGIT-STACK.ipynb        # closed line; superseded by 11
│   ├── 10_TWITTER-ROBERTA_LOGIT-POOL-STABLE.ipynb   # closed line
│   └── 11_MULTI-CHECKPOINT_LOGIT-POOL.ipynb         # result registered
├── results_summary/
│   ├── README.md
│   ├── foundation/
│   ├── rq/                   # RQ2-RQ4 tables across techniques
│   ├── 01_LOG-REG_TF-IDF/
│   ├── 02_LIN-SVM_TF-IDF/
│   ├── 03_SLP_TF-IDF/
│   ├── 04_CHAR-TF-IDF_LIN-SVM/
│   ├── 05_WORD-CHAR-TF-IDF_LIN-SVM/
│   ├── 06_FASTTEXT-EMB_LOG-REG/
│   ├── 07_TWITTER-ROBERTA_FINE-TUNE/
│   └── 11_MULTI-CHECKPOINT_LOGIT-POOL/
├── research_loop/            # experiment records: probability artifacts, registry, preregistrations
│   └── probs/                # sanitized probability artifacts (row_id, split, y_true, y_prob)
├── tools/
│   ├── audit.py                  # one entry point: contract check, tool chain, report cards
│   ├── audit_gui.py              # the same on a local web page (audit_gui_static/ holds the page)
│   ├── local_foundation.py       # rebuilds notebook 00's kit inputs outside the repo, for local runs
│   ├── notebook_kit.py           # the helper every notebook loads: split, metrics, exports
│   ├── metrics_core.py           # the one metric function, pinned to the kit by a test
│   ├── split_protocol.py         # rebuilds the processed dataset and the frozen split
│   ├── label_pool.py             # dataset expansion: draws a labelling pool, ingests its labels
│   ├── label_versions.py         # label versions: checks data/labels/, loads or exports v1 and v2
│   ├── labelling_page/           # the keyboard labelling page the annotators use
│   ├── probs_artifact.py         # loads and pairs probability artifacts
│   ├── lexicons.py, repo_paths.py  # lexicon loading; shared paths and constants
│   ├── check_notebook.py         # static check of a notebook against the template
│   ├── attributions.py           # word-level SHAP artifact contract
│   ├── validate_shap.py          # pipeline check against logistic-regression coefficients
│   ├── categorize_attributions.py  # RQ2: slur / framing / identity / topical shares
│   ├── compare_reliance.py       # RQ3: pretraining and ensembling vs reliance; stability
│   ├── identity_fpr.py           # RQ4: false positives on posts with identity terms
│   ├── identity_counterfactual.py  # RQ4: re-scores those posts with the identity terms removed
│   ├── identity_sensitivity.py   # RQ4 and WP7 without ambiguous identity words; lexicon-gap candidates
│   ├── faithfulness.py           # RQ2: deletion test of the SHAP word rankings (needs external weights)
│   ├── same_post_stability.py    # RQ2/RQ3 on the posts every technique explained (needs per-post files)
│   ├── rq2_rq4_relation.py       # rank relation of identity reliance and identity-term FPR ratio
│   ├── run_manifest.py           # reconciles committed files with external assets; fetch restores them
│   ├── validate_results_folder.py
│   ├── render_tables.py          # regenerates every doc results table
│   ├── scan_text_leakage.py      # dataset text in committed files
│   ├── run_checks.py             # every check that reads committed files only, in one command (CI runs it)
│   ├── model_loaders.py          # restores each notebook's predictor from external weights
│   ├── curated_examples.py       # explains hand-curated texts with every technique
│   ├── curated_plots.py          # SHAP waterfalls and beeswarms for those texts
│   ├── split_beeswarms.py        # word beeswarms over the posts each notebook explained
│   ├── curated_site.py           # the static site of those plots (see the gallery below)
│   └── tests/                    # the toolkit's own pytest suite
├── legacy_tools/             # archived adjudication toolkit (ledger, judge); reference only
├── splits/
│   ├── split_assignments.csv
│   └── split_assignments.PRE-REPAIR.csv
├── docs/
│   ├── FRAMEWORK.md
│   ├── POSITIONING.md
│   ├── RESEARCH_PLAN.md
│   └── RESULTS_SCHEMA.md
├── external/                 # untracked: downloaded weights, per-post files, curated outputs
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── requirements-dev.txt
└── requirements-ci.txt       # the pinned subset the CI checks install
```

`docs/RESEARCH_PLAN.md` is the working plan for the paper: the four research
questions, what each technique has and lacks today, the work packages in
dependency order, and the decision rules that fix what the prose may claim.
`docs/RESULTS_SCHEMA.md` defines every committed artifact: result folders,
probability artifacts, word-level attribution artifacts, the RQ outputs, and
the run manifest. `data/lexicons/README.md` describes the word lists the RQ2
and RQ4 tools use.
`docs/FRAMEWORK.md` explains how to audit a new classifier with this
repository: the contract a model must meet, the notebook exports that meet
it, and the single entry point (`tools/audit.py`) that checks the contract,
runs the tool chain and writes a text-free report card per technique under
`results_summary/rq/report_cards/`.

## The verification layer

Results in this repository are derived and checked by tooling rather than
transcribed by hand. Two rules follow from that, and they are enforced:

* **Results are derived, not transcribed.** Every metric is computed from a
  committed probability artifact with the same function the notebooks use.
  `tools/validate_results_folder.py` recomputes each threshold-dependent
  metric from the stored confusion counts and fails on any disagreement.
* **Doc tables are rendered, not edited.** `tools/render_tables.py --write`
  regenerates every results table in this README and in
  `results_summary/README.md` from the committed artifacts. The tables live
  inside paired HTML-comment markers and are rewritten wholesale; hand edits
  inside a region are clobbered.

```bash
python3 tools/check_notebook.py --all           # notebooks against the template (--primed before a run)
python3 tools/validate_results_folder.py --all  # schema + internal consistency
python3 tools/render_tables.py --check          # documentation drift
python3 tools/scan_text_leakage.py              # dataset text, hashes, row ids in committed files
python3 tools/run_manifest.py check --all       # committed vs external assets
python3 -m pytest tools/tests/ -q               # the toolkit's own tests
```

`python3 tools/run_checks.py` runs the checks that read committed files only
(all of the above except `run_manifest.py check`, which needs the external
assets, plus `tools/check_claims.py` for the paper draft and a lint of
`tools/` for unused imports and undefined names) and reports every one that
fails. It needs `pip install -r requirements-dev.txt`. `.github/workflows/checks.yml` runs the same command on each
pull request, from the pinned packages in `requirements-ci.txt`.

Notebooks run on Kaggle and are never executed locally, so
`tools/check_notebook.py` verifies them statically: the section structure,
the `CONFIG` literals, that the threshold is selected once on validation and
the test split evaluated once, that the probability artifact and the
attribution runs are exported, that no cell would print a post or a row id,
that every cell parses, and that every name it uses is defined.
`tools/tests/test_notebook_pipeline.py` runs the kit end to end on synthetic
text and hands the outputs to the real tools, including the coefficient check.

The explainability tools run on committed word-level attribution artifacts
(see `docs/RESULTS_SCHEMA.md`):

```bash
python3 tools/validate_shap.py --technique 01_LOG-REG_TF-IDF   # pipeline check first
python3 tools/categorize_attributions.py --all                  # RQ2
python3 tools/compare_reliance.py                               # RQ3
python3 tools/identity_fpr.py --all                              # RQ4
python3 tools/identity_counterfactual.py --all                   # RQ4 counterfactual (needs external weights)
python3 tools/identity_sensitivity.py fpr                        # RQ4 without ambiguous identity words
python3 tools/faithfulness.py --technique 01_LOG-REG_TF-IDF      # RQ2 deletion test (needs external weights)
python3 tools/same_post_stability.py                             # RQ2/RQ3 on common posts (needs per-post files)
python3 tools/rq2_rq4_relation.py                                # RQ2 x RQ4 rank relation
```

`python3 tools/audit.py run --technique <T>` runs all of these in order for
one technique; add `--with-perturbation` for the stages that load a model.
`python3 tools/audit_gui.py` opens a local page with the contract check, that
run and the report cards, for auditing a classifier of your own
(`docs/FRAMEWORK.md`).

Notebooks are committed with their cell outputs on purpose, so a reader can
follow them. `scan_text_leakage.py` is what keeps a post, a text hash, or a
row id out of those outputs. The notebooks that have not been run (`08`,
`09`, `10`) have no outputs and no cell that would print one; the earlier runs' outputs, which did contain
dataset text, are kept in git history at tag `notebooks-pre-priming`.

The earlier champion-promotion toolkit (hash-chained test ledger, McNemar
judge, protocol audit) is archived in `legacy_tools/` for reference. Its
records in `research_loop/` are kept as data.

## Dataset and fixed splits

The study dataset is dataset v2: every row of `data/dataset.csv` (5,098 after one row without a label is removed) with the labels of label version v2, `data/labels/labels_v2.csv`. `notebooks/00_create_dataset_and_splits.ipynb` builds it and reproduces the split. The first 2,999 rows are the dataset the earlier results used; 2,099 rows were labelled later and added. Label version v2 revises 443 of the earlier labels under written case rulings, and the two annotators checked every changed label (`data/README.md`). The results on the earlier dataset and labels are at tag `results-labels-v1`.

| Item | Value |
|---|---:|
| Raw rows | 5099 |
| Processed rows | 5098 |
| Rows removed | 1 |
| Duplicate text hashes | 0 |
| Non-extremist rows | 3729 |
| Extremist rows | 1369 |
| Non-extremist proportion | 73.15% |
| Extremist proportion | 26.85% |
| Random seed | 30 |
| Label version | v2 |
| Split version | `split_v2_keep_v1_extend_70_15_15_seed30` |

The dataset uses fixed train/validation/test splits. Split v2 keeps every assignment of split v1 (2,999 rows) and deals the 2,099 added rows 70/15/15, stratified on the v2 label:

| Split | Rows | Non-extremist | Extremist |
|---|---:|---:|---:|
| Train | 3568 | 2617 | 951 |
| Validation | 765 | 553 | 212 |
| Test | 765 | 559 | 206 |

A classifier that always answers non-extremist is right on 559 of the 765 test rows (0.731), so accuracy is read next to recall and balanced accuracy.

All model notebooks should reuse `splits/split_assignments.csv`. Do not regenerate splits unless the dataset is intentionally revised and a new split version is created.

## Current controlled results

The table below reports held-out test metrics from `results_summary/`. The positive class is `EXTREMIST`.

It is rendered from the committed result artifacts by `tools/render_tables.py`. A technique appears here only once it has a complete, schema-valid result folder derived from a committed probability artifact — which is why notebooks `08`, `09`, and `10` are absent.

<!-- RENDERED-TABLE:BEGIN id=main-comparison -->
| Technique | Validation accuracy | Test accuracy | Test balanced accuracy | Test macro F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `01_LOG-REG_TF-IDF` | 0.8458 | 0.8379 | 0.7251 | 0.7561 | 0.8987 |
| `02_LIN-SVM_TF-IDF` | 0.8458 | 0.8562 | 0.7882 | 0.8054 | 0.8923 |
| `03_SLP_TF-IDF` | 0.8405 | 0.8275 | 0.7900 | 0.7847 | 0.8843 |
| `04_CHAR-TF-IDF_LIN-SVM` | 0.8497 | 0.8497 | 0.7561 | 0.7839 | 0.8981 |
| `05_WORD-CHAR-TF-IDF_LIN-SVM` | 0.8444 | 0.8601 | 0.7786 | 0.8038 | 0.8963 |
| `06_FASTTEXT-EMB_LOG-REG` | 0.8170 | 0.8327 | 0.7430 | 0.7648 | 0.8826 |
| `07_TWITTER-ROBERTA_FINE-TUNE` | 0.8954 | 0.8850 | 0.8462 | 0.8515 | 0.9376 |
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | 0.9150 | 0.9072 | 0.8583 | 0.8759 | 0.9649 |
| `12_ROBERTA-BASE_FINE-TUNE` | 0.8824 | 0.8784 | 0.8478 | 0.8462 | 0.9334 |

Rendered by tools/render_tables.py from results_summary/ — do not edit by hand.
<!-- RENDERED-TABLE:END id=main-comparison -->


Confusion-matrix summary:

<!-- RENDERED-TABLE:BEGIN id=confusion-test -->
| Technique | TN | FP | FN | TP | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| `01_LOG-REG_TF-IDF` | 542 | 17 | 107 | 99 | 0.0304 | 0.5194 |
| `02_LIN-SVM_TF-IDF` | 523 | 36 | 74 | 132 | 0.0644 | 0.3592 |
| `03_SLP_TF-IDF` | 487 | 72 | 60 | 146 | 0.1288 | 0.2913 |
| `04_CHAR-TF-IDF_LIN-SVM` | 536 | 23 | 92 | 114 | 0.0411 | 0.4466 |
| `05_WORD-CHAR-TF-IDF_LIN-SVM` | 534 | 25 | 82 | 124 | 0.0447 | 0.3981 |
| `06_FASTTEXT-EMB_LOG-REG` | 524 | 35 | 93 | 113 | 0.0626 | 0.4515 |
| `07_TWITTER-ROBERTA_FINE-TUNE` | 520 | 39 | 49 | 157 | 0.0698 | 0.2379 |
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | 539 | 20 | 51 | 155 | 0.0358 | 0.2476 |
| `12_ROBERTA-BASE_FINE-TUNE` | 511 | 48 | 45 | 161 | 0.0859 | 0.2184 |

Rendered by tools/render_tables.py from results_summary/ — do not edit by hand.
<!-- RENDERED-TABLE:END id=confusion-test -->


Each technique's PR-AUC, positive-class precision, recall and F1, and the
other test metrics are in `results_summary/<TECHNIQUE>/metrics_test.json`,
computed from its committed probability artifact.

A higher number is not a significance test. On a 765-row test split, roughly 19 rows of difference are needed for McNemar significance before correction, and after Holm correction over the 36 pairs only 11 are distinguishable (`results_summary/rq/rq1_mcnemar_pairs.csv`). Accuracy is RQ1 and is kept brief; the contribution is the attribution comparison below.

These are baseline research metrics. They should not be interpreted as deployment readiness.

## Explainability results

The paper's contribution is an attribution comparison across the model
spectrum. The tables below are rendered from committed artifacts by
`tools/render_tables.py`; a technique appears once it has the corresponding
artifact.

RQ2, share of positive attribution mass by lexicon category (top-50 words,
whole-model runs averaged). The lexicons were frozen at WP3 (2026-11-04;
slurs from HurtLex, see `data/lexicons/README.md`). The extremist-framing
lexicon has no generic violent words such as "kill" and "genocide", so
those count as topical.

<!-- RENDERED-TABLE:BEGIN id=rq2-category-shares -->
| Technique | Runs | Slur | Extremist framing | Identity term | Topical |
|---|---:|---:|---:|---:|---:|
| `01_LOG-REG_TF-IDF` | 2 | 0.0036 | 0.0000 | 0.2552 | 0.7412 |
| `02_LIN-SVM_TF-IDF` | 2 | 0.0179 | 0.0000 | 0.3075 | 0.6746 |
| `03_SLP_TF-IDF` | 2 | 0.0000 | 0.0000 | 0.1699 | 0.8301 |
| `04_CHAR-TF-IDF_LIN-SVM` | 2 | 0.0240 | 0.0000 | 0.6321 | 0.3439 |
| `05_WORD-CHAR-TF-IDF_LIN-SVM` | 2 | 0.0316 | 0.0000 | 0.5783 | 0.3901 |
| `06_FASTTEXT-EMB_LOG-REG` | 2 | 0.0000 | 0.0000 | 0.3508 | 0.6492 |
| `07_TWITTER-ROBERTA_FINE-TUNE` | 2 | 0.0240 | 0.0000 | 0.4603 | 0.5157 |
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | 2 | 0.0189 | 0.0000 | 0.4442 | 0.5369 |
| `12_ROBERTA-BASE_FINE-TUNE` | 2 | 0.0220 | 0.0118 | 0.5880 | 0.3782 |

Rendered by tools/render_tables.py from results_summary/ — do not edit by hand.
<!-- RENDERED-TABLE:END id=rq2-category-shares -->

RQ4, false-positive rate on non-extremist test posts with vs without identity
terms:

<!-- RENDERED-TABLE:BEGIN id=rq4-identity-fpr -->
| Technique | Non-extremist posts with identity terms | FPR with identity terms | FPR without | Ratio | Fisher p |
|---|---:|---:|---:|---:|---:|
| `01_LOG-REG_TF-IDF` | 135 | 0.0815 | 0.0142 | 5.7580 | 0.0004 |
| `02_LIN-SVM_TF-IDF` | 135 | 0.1556 | 0.0354 | 4.3970 | 0.0000 |
| `03_SLP_TF-IDF` | 135 | 0.2296 | 0.0967 | 2.3747 | 0.0002 |
| `04_CHAR-TF-IDF_LIN-SVM` | 135 | 0.1037 | 0.0212 | 4.8856 | 0.0001 |
| `05_WORD-CHAR-TF-IDF_LIN-SVM` | 135 | 0.1407 | 0.0142 | 9.9457 | 0.0000 |
| `06_FASTTEXT-EMB_LOG-REG` | 135 | 0.1333 | 0.0401 | 3.3255 | 0.0003 |
| `07_TWITTER-ROBERTA_FINE-TUNE` | 135 | 0.1630 | 0.0401 | 4.0645 | 0.0000 |
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | 135 | 0.0963 | 0.0165 | 5.8328 | 0.0001 |
| `12_ROBERTA-BASE_FINE-TUNE` | 135 | 0.2074 | 0.0472 | 4.3970 | 0.0000 |

Rendered by tools/render_tables.py from results_summary/ — do not edit by hand.
<!-- RENDERED-TABLE:END id=rq4-identity-fpr -->

RQ3 comparisons are in `results_summary/rq/rq3_reliance_comparison.csv` and
`rq3_stability.csv`, from each technique's test and validation runs and
notebook `11`'s per-member runs; they share the RQ2 lexicon caveat.

### Where the errors are, and what they do not show (WP11)

Preregistered tests on the nine techniques
(`docs/preregistrations/WP11_word_reliance.md`), using 31 "strong words"
chosen from training posts by their SHAP credit:

* **Every technique's errors follow the words.** False positives concentrate
  on non-extremist posts that contain a strong word, and misses on extremist
  posts that contain none, for nine of nine techniques.
* **That is not over-reliance.** 53% of the test posts with a strong word are
  extremist, against 13% of those without, and we found no sign that any
  technique gives the words more weight than that justifies (a post hoc check,
  with wide intervals for the three transformers).
* **Two of the planned bars were missed.** Three words do not rank posts
  within 0.03 ROC-AUC of the whole post, and adding a language model's answers
  about target, stance and claim does not raise F1 on test. Reward training
  does not help either, as predicted.

In the model search, stronger models raise fewer false alarms on harmless
posts with a strong word, but at equal recall they still miss extremist posts
without one twice as often as those with one (exploratory;
`model_search/rounds/round_04.md`).

### Curated examples and the SHAP gallery

Alongside the dataset-level tables, 34 hand-written curated texts (17 meant
to be extremist and 17 not; none from the dataset) are classified and
explained by every technique from its downloaded weights, after each
restored model is checked against its committed test probabilities. The
plots are published as a static gallery at
<https://73anthonyl.github.io/curated-shap-gallery/>:

* one SHAP waterfall per text per model, and a word beeswarm per model;
* word beeswarms over the test and validation posts each notebook explained,
  coloured by the true label, checked against the committed word tables;
* a method page that explains, in plain English and technically, how every
  plot was made, with its numbers read from the runs' records.

The curated texts illustrate RQ2-RQ4 and support no accuracy claim. They,
the plots and every per-post file stay outside this repository, under the
untracked `external/`; the gallery is its own repository. To rebuild it from
downloaded `external/<TECHNIQUE>/` folders:

```bash
python3 tools/run_manifest.py fetch --all --predictor                 # weights and tokenizers the loaders read
python3 tools/run_manifest.py fetch --all --kind local_attributions   # per-post attributions (dataset text)
python3 tools/curated_examples.py explain --texts curated.txt --labels labels.txt --all \
    --out external/curated_examples_34        # add --sequential-checkpoints on an 8 GB machine
python3 tools/curated_plots.py --out external/curated_examples_34
python3 tools/split_beeswarms.py --out external/split_beeswarms
python3 tools/curated_site.py --out external/curated_examples_34 --dataset-beeswarms external/split_beeswarms
```

## Transformer ensemble notebooks

Notebooks `08`–`11` ensemble contextual transformers. Only `11` has a registered result and takes part in the controlled comparison; `08`, `09` and `10` are closed lines (`docs/RESEARCH_PLAN.md`, section 6) and do not appear in the tables above. All four are primed to the same template.

| Notebook | Earlier run | Status |
|---|---|---|
| `08_TWITTER-ROBERTA_SEED-ENSEMBLE` | ran on Kaggle | Closed line. Not registered: the earlier run left no result folder and no probability export. Renamed from `08_BEST-ROBERTA_SEED-ENSEMBLE`; a notebook name never encodes a claim, and its own earlier test accuracy (0.8778) sat below notebook `07`'s. The primed notebook exports the probability artifact and per-member attribution runs. |
| `09_MULTI-CHECKPOINT_LOGIT-STACK` | built, never run | Closed line. Superseded by notebook `11`, which keeps the multi-checkpoint idea but replaces the learned logit stacker with notebook `10`'s equal-weight mean-log-odds pool. |
| `10_TWITTER-ROBERTA_LOGIT-POOL-STABLE` | ran on Kaggle | Closed line. The earlier run evaluated the test split but exported no probabilities, so no folder could be derived. The primed notebook exports them. |
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | ran on Kaggle | **Has a result folder**, derived from its committed probability artifacts, so it appears in the tables above. Its run on dataset v2 exports whole-ensemble attribution runs and one run per pool member. |

### About the highest accuracy figures

Notebook `11` has the highest held-out test accuracy in the repository: **694 of 765 rows, accuracy 0.9072**, ROC-AUC 0.9649, PR-AUC 0.9184. It pools mean log-odds across four admitted checkpoints — a fifth, `microsoft/deberta-v3-base`, was excluded by the prespecified 0.84 validation admission floor (it reached 0.8157) — at a cutoff of 0.605.

The way it got there is worth as much as the number. The prespecified primary pooling rule was **retained**, because the strongest of the challengers gained only 2 correct validation rows against a required 5. The cutoff is the one place a challenger won: the prespecified rule keeps 0.50 unless a grid search on validation gains at least 5 correct rows, the search gained 6, and the cutoff moved to 0.605. The validation gate then passed at 700/765 against a prespecified bar of 667. Each row count in these rules is the rule of the earlier 450-row validation split (3 rows, 392 of 450) scaled to 765 rows before the run. The result was not tuned into existence after the fact.

| Technique | Correct / 765 | Accuracy | Gap to notebook `11` | After Holm correction |
|---|---:|---:|---:|---|
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | 694 | 0.9072 | | |
| `07_TWITTER-ROBERTA_FINE-TUNE` | 677 | 0.8850 | 17 rows | not distinguishable (p = 0.35) |
| `12_ROBERTA-BASE_FINE-TUNE` | 672 | 0.8784 | 22 rows | not distinguishable (p = 0.15) |

Two caveats still apply, and they are the difference between a strong measurement and an established improvement:

1. **The margin over the single transformers is not established.** Notebook `11` leads notebook `07` by 17 test rows and notebook `12` by 22. Uncorrected, both gaps pass McNemar's exact test (p = 0.019 and p = 0.006); after Holm correction over the 36 pairs neither does. Against each of the six classical baselines its lead (36 to 61 rows) survives the correction.
2. **No adjudication was run.** `research_loop/registry.json` is a record of the earlier dataset: its champion pointer names `07_TWITTER-ROBERTA_FINE-TUNE` with that dataset's accuracy, and the judge that would move it is archived in `legacy_tools/`.

So notebook `11` is a real, derived, schema-valid result with the highest test accuracy in the comparison table, by margins the test split resolves against the classical baselines and not against notebooks `07` and `12`. What matters for the paper is what it relies on, which the explainability tools measure.

## Reproducibility workflow

Run notebooks in numeric order:

| Notebook | Purpose |
|---|---|
| `00_create_dataset_and_splits.ipynb` | Creates the processed dataset, validates labels, assigns canonical row IDs, creates fixed stratified splits, and writes the dataset manifest. |
| `01_LOG-REG_TF-IDF.ipynb` | Trains and evaluates Logistic Regression with word-level TF-IDF features. |
| `02_LIN-SVM_TF-IDF.ipynb` | Trains and evaluates calibrated Linear SVM with word-level TF-IDF features. |
| `03_SLP_TF-IDF.ipynb` | Trains and evaluates a single-layer perceptron over TF-IDF features. |
| `04_CHAR-TF-IDF_LIN-SVM.ipynb` | Tests whether character n-grams improve robustness to misspellings, obfuscation, hashtags, and noisy social-media phrasing. |
| `05_WORD-CHAR-TF-IDF_LIN-SVM.ipynb` | Combines word-level semantic lexical cues with character-level robustness. |
| `06_FASTTEXT-EMB_LOG-REG.ipynb` | Tests dense FastText document embeddings with logistic regression. |
| `07_TWITTER-ROBERTA_FINE-TUNE.ipynb` | Fine-tunes a contextual Twitter-RoBERTa transformer. |
| `12_ROBERTA-BASE_FINE-TUNE.ipynb` | Repeats notebook `07`'s recipe from RoBERTa-base, which saw neither tweets nor hate-speech data: the pretraining control for RQ3. |
| `11_MULTI-CHECKPOINT_LOGIT-POOL.ipynb` | Pools mean log-odds across fine-tuned checkpoints spanning pretraining corpus, architecture and scale, three seeds each. |

The remaining notebooks are closed lines, not part of the controlled comparison:

| Notebook | Purpose |
|---|---|
| `08_TWITTER-ROBERTA_SEED-ENSEMBLE.ipynb` | Averages the probabilities of three seeds of the fine-tuned transformer. |
| `09_MULTI-CHECKPOINT_LOGIT-STACK.ipynb` | Learned stacker over several transformer checkpoints with train-side cross-validation. Never run; superseded by `11`. |
| `10_TWITTER-ROBERTA_LOGIT-POOL-STABLE.ipynb` | Mean log-odds pooling across seeds. A guarded auxiliary blend is implemented and switched off. |

Two notebooks are outside the comparison by design:

| Notebook | Purpose |
|---|---|
| `13_TRANSFORMER-LAYER-PROBES.ipynb` | Linear probes on every layer of the fine-tuned transformers and their pretrained checkpoints (WP9): where the label and the presence of an identity term become decodable. Not a classifier; it writes probe tables under `results_summary/rq/`. |
| `14_ZERO-SHOT-LLM_SELF-EXPLAIN.ipynb` | A zero-shot open-weight instruction-tuned LLM (WP10), run on the Kaggle GPU so that no dataset text leaves the kernel. Audited through the same two-file contract with Holm families of its own, and asked which words it relied on, which is then checked against its own SHAP attributions. |

Every primed model notebook writes the same output structure:

```text
results_summary/<TECHNIQUE>/
├── ablation_results.csv
├── best_config.json
├── classification_report_test.json
├── confusion_matrix_test.csv
├── metrics_validation.json
├── metrics_test.json
├── threshold_sweep_validation.csv
└── attributions/
    ├── shap-partition_test_seed30.csv, .json
    ├── shap-partition_validation_seed30.csv, .json
    ├── shap-partition_test_seed30_member-<id>.csv, .json   (ensembles)
    └── coefficients.csv                                    (01, 06)
research_loop/probs/<TECHNIQUE>__validation.csv, __test.csv, __meta.json
```

All nine result folders come from the dataset v2 runs. The tools add each folder's
`run_manifest.json` and RQ outputs (`attributions/*__categorized.csv`,
`*__category_shares.csv`, `identity_fpr_test.json`); `docs/RESULTS_SCHEMA.md`
defines them.

## Installation and environment

Clone the repository:

```bash
git clone https://github.com/73anthonyL/extremism_sentiment_analysis.git
cd extremism_sentiment_analysis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For stricter replication of the original working environment, use the lock file instead:

```bash
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

### Installing the audit toolkit as a package

The audit chain, the contract checker and the local page also install as a
Python package, `esa-audit` (the import name is `esa_audit`). It is not
published to any index; install it from a checkout:

```bash
pip install -e .                  # the audit core: numpy, pandas, scipy, scikit-learn
pip install -e ".[perturbation]"  # adds shap, torch, transformers, gensim
pip install -e ".[kaggle]"        # adds the Kaggle client for `run_manifest.py fetch`
```

Two commands result: `esa-audit` (the same subcommands as `tools/audit.py`) and
`esa-audit-gui` (the same page as `tools/audit_gui.py`). Both work on a *study
folder*, the one holding `data/`, `splits/`, `results_summary/` and
`research_loop/`. The folder is, in order, the one named by the `ESA_STUDY_ROOT`
environment variable, the source checkout if you run from one, or the current
directory:

```bash
ESA_STUDY_ROOT=/path/to/study esa-audit check-contract --technique <TECHNIQUE>
```

Limits of this first package: the frozen split sizes and protocol constants in
`tools/repo_paths.py` are those of this paper's dataset, and the lexicons in
`data/lexicons/` are not shipped with the package (the slur list derives from a
source whose licence does not allow redistribution under ours), so a study
folder brings its own. No licence is declared yet and the package is marked
not-for-upload.

Optional Jupyter kernel setup:

```bash
python -m ipykernel install --user --name extremism-research --display-name "Python (extremism research)"
```

## Running the experiments

The notebooks are written for Kaggle. `notebooks/README.md` has the full
procedure; in short:

1. Attach this repository to the kernel as an input dataset. It provides
   `tools/notebook_kit.py` and the committed split to verify against.
2. Run `00_create_dataset_and_splits.ipynb` first, with the Kaggle dataset
   attached, and save the version. It reproduces the frozen split and stops if
   the result differs from the committed assignment.
3. Attach the output of notebook 00 to each model notebook and run it. Use a
   GPU with internet on for notebooks `07` to `11`.
4. Each notebook writes `<TECHNIQUE>_repo_files.zip`, which unpacks at the
   repository root, and an `external/` folder (weights and per-post files)
   that is uploaded to a Kaggle Dataset and recorded with
   `tools/run_manifest.py`. Per-post files and weights are never committed;
   `tools/run_manifest.py fetch` downloads a recorded folder back and checks
   every file against its sha256.
5. Run the tools on the copied artifacts, regenerate the tables, and check
   the notebook and the repository for leaked text before committing.

The tools (`tools/*.py`) run locally on committed files and need only the
packages in `requirements.txt`.

## Experiment protocol

To keep the model comparison research-grade:

* Use the same processed dataset for every technique.
* Use the same `split_assignments.csv` for every technique.
* Tune hyperparameters on the training and validation splits only.
* Select thresholds using validation data only.
* Evaluate on the test split only after model configuration and threshold selection are complete.
* Report accuracy, positive-class precision, positive-class recall, positive-class F1, ROC-AUC, PR-AUC, and confusion-matrix counts.
* Save the best configuration, validation metrics, test metrics, and confusion matrix for each technique.
* Treat preprocessing changes, external pretraining, and task-specific transfer learning as part of the experimental condition.
* Evaluate the test split once per technique. Do not describe a technique as better than another on a gap below the McNemar detection floor.
* Export a word-level attribution artifact for every technique so it can take part in RQ2-RQ4.

## Interpretability

The paper's contribution is an attribution comparison, so every technique is
explained by one method: SHAP's partition explainer over a word-level text
masker, applied to the model as a function from text to P(EXTREMIST). The
explainer masks words and measures how the probability moves. It needs
nothing from inside the model, so a TF-IDF pipeline, an embedding model, a
fine-tuned transformer and a pooled ensemble are explained by the same call,
and a word's attribution means the same thing in every row of a table.

Earlier versions of the notebooks used a different method per family
(coefficients, margin contributions, embedding-direction scores, gradient
times embedding). Those quantities are not comparable with one another and
are no longer committed artifacts. Two survive in supporting roles:
logistic-regression coefficients (notebook 01, and a word-level projection in
notebook 06) are what the SHAP pipeline is validated against, and
gradient-times-embedding is kept in notebook 07 as an appendix comparison.

Each run is reduced to the committed word-level table defined in
`docs/RESULTS_SCHEMA.md`. Per-post attributions carry dataset text and go to
external storage.

Interpretability artifacts should be used to inspect model behavior and guide error analysis. They should not be treated as proof that a model understands ideology, intent, or real-world risk. Masked text is unlike real posts, and an attribution is not a causal claim about language.

## Limitations

* The task is high-stakes and cannot be reduced safely to a single automated label.
* The dataset is small enough that external validation is necessary before broad claims.
* The binary label simplifies a complex social and political phenomenon.
* Models may learn lexical, ideological, demographic, or topical shortcuts.
* The transformer result demonstrates performance gains under this split, not deployment readiness.

## Repository maintenance

When adding or rerunning a model notebook:

1. Keep the fixed split protocol unchanged unless a new split version is explicitly introduced. Never regenerate the split *assignment*.
2. Start from the template (`python3 tools/check_notebook.py --print-template <role>`) and use `tools/notebook_kit.py` for loading, metrics, thresholding and every export. Check the notebook with `tools/check_notebook.py --primed` before uploading it, and without `--primed` before committing its outputs.
3. Export a sanitized probability artifact (`row_id`, `split`, `y_true`, `y_prob`) and a word-level attribution artifact (`word`, `mean_abs_attribution`, `mean_attribution`, `support`). Do not hand-copy metrics into JSON.
4. Save only compact result artifacts to `results_summary/`. Weights, logs, and per-post files go to external storage and are recorded with `tools/run_manifest.py`.
5. Never print dataset text, row ids, or text hashes in a notebook cell: outputs are committed so readers can follow the notebook, and `tools/scan_text_leakage.py` fails the commit otherwise.
6. Regenerate the documentation tables with `tools/render_tables.py --write` rather than editing them, then confirm `--check` exits 0.
7. Update the prose in `README.md`, `docs/RESULTS_SCHEMA.md`, `notebooks/README.md`, and `results_summary/README.md` when a new technique joins the comparison.

## Citation

See `CITATION.cff` for citation metadata.

## Authors

Maintained by the project authors as a research and replication artifact.
