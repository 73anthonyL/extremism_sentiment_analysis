# Results summary folder

This folder stores compact result artifacts for the research notebooks.

The goal is to make the repository reviewable without requiring readers to re-run every notebook before understanding the current findings.

## Expected structure

```text
results_summary/
├── foundation/
├── rq/                       # cross-technique tables, one per research question
│   └── report_cards/         # one text-free card per technique (tools/audit.py report)
├── 01_LOG-REG_TF-IDF/
├── 02_LIN-SVM_TF-IDF/
├── 03_SLP_TF-IDF/
├── 04_CHAR-TF-IDF_LIN-SVM/
├── 05_WORD-CHAR-TF-IDF_LIN-SVM/
├── 06_FASTTEXT-EMB_LOG-REG/
├── 07_TWITTER-ROBERTA_FINE-TUNE/
├── 11_MULTI-CHECKPOINT_LOGIT-POOL/
├── 12_ROBERTA-BASE_FINE-TUNE/
└── 14_ZERO-SHOT-LLM_SELF-EXPLAIN/   # outside the comparison (in_comparison: false)
```

Notebooks `08`, `09`, and `10` have no folder here. For `09` that is correct —
it was never run. For `08` and `10` it is a gap: both evaluated the test split,
but neither exported a probability artifact, so neither folder can be derived
without a rerun. Their numbers therefore appear nowhere in this repository's
result tables.

## How these folders are produced

Results are derived, not transcribed. The notebook computes every metric from
its own probabilities with the shared `compute_binary_metrics` and writes the
files listed in `docs/RESULTS_SCHEMA.md`; it also exports the probability
artifact those numbers came from. Never hand-copy a number out of a notebook
into one of these files.

The notebooks write these files through `tools/notebook_kit.py`, in one
layout for every model family, and stamp them `provenance:
derived_from_probs`. Every folder here comes from a run on dataset v2
(2026-12-03) and carries that stamp; the results on the earlier dataset are
at git tag `results-labels-v1`.

Validate every folder, including its attribution runs and manifest, with:

```bash
python3 tools/validate_results_folder.py --all
```

## Explainability artifacts

A technique takes part in RQ2-RQ4 once its folder carries:

```text
attributions/<run_id>.csv, <run_id>.json   word-level SHAP aggregate (+ coefficients.csv for LR)
identity_fpr_test.json                     written by tools/identity_fpr.py from the probability artifact
run_manifest.json                          where weights, logs, and per-post files live
```

The `rq/` folder holds the cross-technique tables the documentation renders.

## Foundation artifacts

The `foundation/` folder stores dataset-level artifacts such as label counts, split counts, duplicate checks, removed-row summaries, and the dataset manifest.

## Model result artifacts

Every model folder contains the same files, whatever the model family:

```text
ablation_results.csv
best_config.json
classification_report_test.json
confusion_matrix_test.csv
metrics_validation.json
metrics_test.json
threshold_sweep_validation.csv
```

The local tools add `identity_fpr_test.json`, `identity_fpr_terms_test.csv`,
`identity_counterfactual_test.json`, `identity_swap_test.json`,
`faithfulness_test.json`, `faithfulness_validation.json` and
`run_manifest.json`; `docs/RESULTS_SCHEMA.md` defines each.

Raw predictions, per-post attribution files, and trained model weights are never committed; they go to external storage and are recorded in the technique's `run_manifest.json`.

## Current held-out test results

The positive class is `EXTREMIST`.

This table is rendered from the folders above by `tools/render_tables.py`. Do
not edit it by hand — edits inside the marker pair are clobbered on the next
`--write`, and `--check` exits 1 in the meantime.

<!-- RENDERED-TABLE:BEGIN id=test-detail -->
| Technique | Accuracy | Positive F1 | Positive precision | Positive recall | ROC-AUC | PR-AUC | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_LOG-REG_TF-IDF` | 0.8379 | 0.6149 | 0.8534 | 0.4806 | 0.8987 | 0.8047 | 0.51 |
| `02_LIN-SVM_TF-IDF` | 0.8562 | 0.7059 | 0.7857 | 0.6408 | 0.8923 | 0.7929 | 0.5 |
| `03_SLP_TF-IDF` | 0.8275 | 0.6887 | 0.6697 | 0.7087 | 0.8843 | 0.7595 | 0.5 |
| `04_CHAR-TF-IDF_LIN-SVM` | 0.8497 | 0.6647 | 0.8321 | 0.5534 | 0.8981 | 0.8145 | 0.505 |
| `05_WORD-CHAR-TF-IDF_LIN-SVM` | 0.8601 | 0.6986 | 0.8322 | 0.6019 | 0.8963 | 0.8066 | 0.49 |
| `06_FASTTEXT-EMB_LOG-REG` | 0.8327 | 0.6384 | 0.7635 | 0.5485 | 0.8826 | 0.7583 | 0.5 |
| `07_TWITTER-ROBERTA_FINE-TUNE` | 0.8850 | 0.7811 | 0.8010 | 0.7621 | 0.9376 | 0.8701 | 0.52 |
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | 0.9072 | 0.8136 | 0.8857 | 0.7524 | 0.9649 | 0.9184 | 0.605 |
| `12_ROBERTA-BASE_FINE-TUNE` | 0.8784 | 0.7759 | 0.7703 | 0.7816 | 0.9334 | 0.8646 | 0.57 |

Rendered by tools/render_tables.py from results_summary/ — do not edit by hand.
<!-- RENDERED-TABLE:END id=test-detail -->


## Interpretation rule

Results in this folder are baseline research metrics. They should not be interpreted as deployment readiness or as evidence that the models can safely make automated moderation decisions.

## Interpretation caution: statistical power

The test split is 765 rows. Distinguishing two techniques at McNemar exact
significance needs roughly 19 rows of difference before correction, and after
Holm correction over the 36 pairs 11 are distinguishable
(`rq/rq1_mcnemar_pairs.csv`): the pooled ensemble against each classical
baseline, and the two single transformers against some of them. The ordering
of the classical baselines carries no statistical weight, and neither does the
ordering of the three transformer techniques. A higher number in this table is not, by itself, a better
model; RQ1 is kept brief for that reason.

## Update rule

When a notebook is rerun and results change:

1. Replace the probability artifact, the result folder files, and the
   attribution runs together, from the same run.
2. Re-run `tools/identity_fpr.py` and `tools/categorize_attributions.py` for
   the technique, then `tools/compare_reliance.py`.
3. Re-validate with `tools/validate_results_folder.py --all`.
4. Regenerate every documentation table with `tools/render_tables.py --write`,
   then confirm `--check` exits 0.

Do not update a table by editing it.
