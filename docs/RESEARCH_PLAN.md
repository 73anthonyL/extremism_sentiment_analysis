# Research plan

Status as of 2026-11-04 (WP0, WP1, WP2, WP7 and WP8 closed). This is the working plan for the paper. It says what
the paper claims, which research question each piece of work serves, what
exists today, what is missing, in what order the gaps get closed, and what
rule decides when each question is answered. Update it when a work package
closes or a decision changes; do not let it drift from `README.md`.

`README.md` summarises the project, `docs/RESULTS_SCHEMA.md` defines every
committed artifact, and `notebooks/README.md` holds the notebook conventions.
`docs/POSITIONING.md` (2026-11-04) frames the paper as three contributions: an
auditing framework, explanation-derived findings about detection, and a
section on why the task is hard. It also adds WP7 to WP10. This document does
not repeat them.

## 1. Thesis and contribution

The paper is an **explainability study**, not a classifier paper. Its
contribution is a like-for-like SHAP attribution comparison across the model
spectrum for one binary task, extremist versus non-extremist social-media
text, on one frozen split:

* classical linear models over TF-IDF (word, character, word+character),
* a single-layer perceptron over TF-IDF,
* logistic regression over static FastText embeddings,
* fine-tuned contextual transformers with different pretraining lineages
  (Twitter-RoBERTa, HateBERT, a hate-speech-tuned RoBERTa, a plain RoBERTa
  control), and
* a logit-pooled heterogeneous transformer ensemble.

Every attribution is reduced to the same committed artifact (word-level mean
SHAP over posts containing the word) and categorised with the same four
lexicon categories: **extremist framing, identity term, slur, topical**. The
question is not which model scores highest. It is what each model relies on,
whether pretraining lineage or ensembling changes that reliance, and whether
reliance on identity terms shows up as false positives on benign posts that
mention a community.

Three framing rules follow from this and are non-negotiable in the prose:

1. Extremism detection is **not** described as unexplored. It is a studied
   task; the novelty is the cross-model attribution comparison.
2. Labels are post-level and features are text-only. We detect extremist
   content in a post. We do not detect accounts, intent, or radicalisation
   over time, and the paper says so as a limitation.
3. A higher accuracy is not a better model. The 765-row test split needs
   about 19 rows of difference for McNemar significance. "Better" and
   "outperforms" are reserved for gaps that clear that floor.

## 2. Research questions

The paper and the results folder are organised by research question, never
by model family. Each question has one tool that answers it, one committed
artifact it reads, and one done-criterion.

### RQ1. How accurate are the models, and which gaps are real?

*Question.* Under one split and one protocol, how do the model families
compare on held-out test accuracy, balanced accuracy, macro F1, ROC-AUC, and
PR-AUC, and which pairwise gaps exceed the McNemar detection floor?

*Hypothesis.* Contextual transformers clear the floor against every classical
baseline. Gaps among classical baselines, and gaps among transformer variants,
do not. The ensemble's lead over the single fine-tuned transformer (9 rows)
does not.

*Artifact.* `research_loop/probs/<TECHNIQUE>__{validation,test}.csv` and the
result folder derived from it (`tools/validate_results_folder.py`).

*Rendered as.* The `main-comparison`, `test-detail`, and `confusion-test`
tables, plus one pairwise McNemar table over discordant pairs computed from
the probability artifacts. RQ1 gets one short section in the paper.

*Done when.* Every technique in the comparison has a committed probability
artifact and a result folder derived from it, and the McNemar table is
computed from those artifacts rather than transcribed.

### RQ2. What does each model rely on?

*Question.* For each model, what share of the top-K attributed words, and of
the positive attribution mass toward `EXTREMIST`, falls in each of the four
lexicon categories?

*Hypothesis.* Classical TF-IDF models put a larger share of positive mass on
identity terms and slurs than fine-tuned transformers do, and a smaller share
on extremist framing. The character-level models sit closest to the topical
category because their words are noisier.

*Artifact.* `results_summary/<TECHNIQUE>/attributions/<run_id>.csv` with its
sidecar, produced by the notebook under the contract in
`tools/attributions.py`, categorised by `tools/categorize_attributions.py`
into `rq/rq2_category_shares.csv`.

*Precondition.* `tools/validate_shap.py` passes on the logistic-regression
run (sign agreement at least 0.90 on the top-K coefficients, Spearman at least
0.80 over shared words). No cross-model claim is made before that.

*Amendment, 2026-12-03 (dataset v2), written before any cross-model
attribution result on dataset v2 was computed.* The bar is unchanged. What
changes is which run it gates. The precondition names the
logistic-regression run; the audit had applied it to every whole-model run
of the anchor, test and validation. On dataset v2 the anchor's test run
meets both bars (Spearman 0.801, sign agreement 1.00) and its
validation run meets the sign bar (1.00) and misses the Spearman bar
(0.775). From this date the gate is the anchor's check on its test run,
the run every cross-model claim in RQ2 and RQ3 is made on. A miss on another
split does not stop the analysis: it is printed on every report card, and any
comparison that uses that split's runs (the RQ3 stability figures) is reported
as not covered by the pipeline check. This narrows the gate after seeing the
miss, and the paper says so. The reasons, and the evidence that the explainer
itself is unchanged, are under WP2.

*Rendered as.* The `rq2-category-shares` table, one row per technique, and
per-technique top-word tables with category labels in the appendix.

*Done when.* Every technique in the comparison has at least one whole-model
run categorised, the LR validation check passes, and the stability check in
RQ3 shows the shares are not seed artefacts.

### RQ3. Does pretraining lineage or ensembling change that reliance?

*Question.* Holding the fine-tuning recipe fixed, do transformers with
different pretraining corpora (Twitter, hate-speech, general web) differ in
category shares? Does pooling several such models change the reliance of the
whole ensemble relative to its members?

*Hypothesis.* Hate-speech pretraining raises the share of mass on slurs and
identity terms relative to a plain RoBERTa control; Twitter pretraining
raises the share on topical and framing vocabulary. Pooling moves the
ensemble's shares toward the member mean and reduces reliance variance, but
does not remove identity-term reliance.

*Artifact.* The same attribution runs as RQ2, with per-member runs for the
ensemble (`member` set in the sidecar) and two whole-model runs per
technique over different posts: one explains the test split, one the
validation split. `tools/compare_reliance.py` writes
`rq/rq3_reliance_comparison.csv` and `rq/rq3_stability.csv`.

*Rendered as.* A pretraining-lineage table (one row per transformer, shares
of positive mass per category, with the across-run standard deviation), a
members-versus-whole table for the ensemble, and the stability table.

*Done when.* At least three transformer lineages plus the ensemble have two
or more whole-model runs each, the stability table reports the across-run
standard deviation for every share that appears in the prose, and every
difference claimed in the prose is larger than the pooled standard deviation
of the runs being compared.

### RQ4. Do identity terms drive false positives?

*Question.* Per model, is the false-positive rate on non-extremist test posts
that mention an identity term higher than on those that do not?

*Hypothesis.* Yes for every model, and the ratio is largest for the models
whose RQ2 share on identity terms is largest. When this was written,
notebook 11 showed a ratio of 4.2 on dataset v1 (0.119 versus 0.028, Fisher
exact p = 0.006, 67 posts with identity terms among 280 negatives).

*Artifact.* The probability artifact plus the locked threshold, read by
`tools/identity_fpr.py`, which writes `identity_fpr_test.json`, the per-term
counts, and `rq/rq4_identity_fpr.csv`.

*Rendered as.* The `rq4-identity-fpr` table and a scatter of RQ2 identity
share against RQ4 FPR ratio, one point per technique.

*Done when.* Every technique in the comparison has a row in the RQ4 table,
and the RQ2-versus-RQ4 relation is reported with its rank correlation and
the number of techniques behind it.

*Intervention.* WP7 (`tools/identity_counterfactual.py`) removes the
identity terms from the same posts and re-scores them. It reports the false
positives that clear and, for extremist posts, the recall cost of the same
edit. See WP7 for the results.

## 3. Where things stand

Techniques in the controlled comparison and what each one has today.

| Technique | Result folder | Probability artifact | Attribution run | Coefficients | RQ2 | RQ3 | RQ4 |
|---|---|---|---|---|---|---|---|
| `01_LOG-REG_TF-IDF` | yes, derived | yes | 2 whole-model | yes, check PASS on the test run (the gate); validation run below the bar | **yes** | **yes** | **yes** |
| `02_LIN-SVM_TF-IDF` | yes, derived | yes | 2 whole-model | n/a | **yes** | **yes** | **yes** |
| `03_SLP_TF-IDF` | yes, derived | yes | 2 whole-model | n/a | **yes** | **yes** | **yes** |
| `04_CHAR-TF-IDF_LIN-SVM` | yes, derived | yes | 2 whole-model | n/a | **yes** | **yes** | **yes** |
| `05_WORD-CHAR-TF-IDF_LIN-SVM` | yes, derived | yes | 2 whole-model | n/a | **yes** | **yes** | **yes** |
| `06_FASTTEXT-EMB_LOG-REG` | yes, derived | yes | 2 whole-model | yes, check PASS (calibration point) | **yes** | **yes** | **yes** |
| `07_TWITTER-ROBERTA_FINE-TUNE` | yes, derived | yes | 2 whole-model | n/a | **yes** | **yes** | **yes** |
| `11_MULTI-CHECKPOINT_LOGIT-POOL` | yes, derived | yes | 2 whole-model + 4 member (test) | n/a | **yes** | **yes** | **yes** |
| `12_ROBERTA-BASE_FINE-TUNE` | yes, derived | yes | 2 whole-model | n/a | **yes** | **yes** | **yes** |

Every result folder is derived from a committed probability artifact
(`provenance: derived_from_probs`, `recomputable: true`), from the Kaggle
runs on dataset v2 of 2026-12-03 (the dataset v1 results are at tag
`results-labels-v1`). The notebook 00 run reproduced split v2 and verified
it against the committed mirror. RQ2 to RQ4 use the lexicons frozen at WP3
(2026-11-04). RQ3's pretraining-lineage contrast has its control: notebook
12 ran for the first time on dataset v2.

Other facts that shape the order of work:

* **The RQ1 significance table exists** (dataset v2, 2026-12-03).
  `tools/mcnemar_pairs.py` reads the nine test artifacts and locked
  thresholds. 11 of 36 pairs clear Holm-corrected significance: the
  ensemble (11) against every classical technique, 07 against 01, 03 and
  06, and 12 against 03 and 06. No classical-versus-classical gap clears
  it, and the three transformer techniques are not resolved from one
  another (07 versus 11: 17 rows, Holm p 0.35; 11 versus 12: 22 rows, Holm
  p 0.15; 07 versus 12: 5 rows). 21 of the 765 test posts are wrong for all
  nine techniques, 17 of them extremist posts, and 522 are right for all
  nine. Before correction the smallest gap that reaches p < 0.05 is 17 rows
  and the largest that does not is 19, so "about 19 rows" is the working
  floor on this split.
* **Cross-technique word agreement exists** (dataset v2, 2026-12-03).
  `tools/word_agreement.py` compares the committed whole-model test tables
  word by word, with no lexicon. Three words are in every technique's
  top-50 by positive attribution ("muslims", "muslim" and the hashtag
  "deportthemall"), six more are in eight of the nine lists, and 75 of the
  168 words in any top-50 belong to one technique only. 01 and 02 agree
  closely (Spearman 0.93, top-50 Jaccard 0.67) and the transformers
  moderately (07 with 11 0.69; 12 with them 0.49 and 0.57); across families
  agreement is 0.2 to 0.3. On their own runs, 60% (07), 70% (11) and 74%
  (12) of the transformers' top-50 positive words occur in a single
  explained post, against 16 to 34% for the classical models, but on 200
  versus 765 posts. On the same 200 test posts
  (`rq2_same_post_support.csv`) the classical shares rise to 34 to 48% and
  stay below every transformer's. Under a post-level bootstrap the
  single-post share is a replicate spread, not an interval
  (`rq2_bootstrap_same_post.csv`). On paired draws 07's excess over 01, 02
  and 05 has lower bounds of 0.14, 0.10 and 0.02, and its difference from 04
  spans 0.00 to 0.20. The comparison stays descriptive.
* **The identity counterfactual exists** (WP7; dataset v2, 2026-12-04).
  `tools/identity_counterfactual.py` re-scores the 257 test posts that contain
  an identity-lexicon match (135 non-extremist, 122 extremist) with the
  matches removed, using each technique's restored predictor at its locked
  threshold. On the original texts every restored predictor matches its
  committed test probabilities to within 0.0066. On the 135 non-extremist
  posts, removal lowers p(extremist) for all nine techniques (Holm-adjusted
  Wilcoxon p <= 2.7e-10 over the 36 rows). For 07 and 11 the mean shift is
  0.120 and 0.104 but the median is 0.008 and 0.014, so the shift sits in a
  minority of posts; 12's mean is 0.166 and its median 0.080. Removal clears
  18 of 22 original false positives for 07, 11 of 13 for 11 and 20 of 28 for
  12 (Holm-adjusted McNemar p = 0.0060, 0.013 and 4.2e-4), against 6 to 10 of
  11 to 31 for the classical techniques, none of whose flip tests survives
  Holm (smallest 0.070). On the 122 extremist posts the same edit unflags 32
  of 100 flagged posts for 07, 44 of 99 for 11 and 49 of 105 for 12, and 17 to
  24 for the classical techniques; every technique's loss survives Holm
  (largest p 0.0026). Removal therefore trades false positives for recall.
  Substitution with a control panel is the stricter control, and on dataset v2
  it reproduces removal for every technique: p(extremist) falls on the
  non-extremist posts for all nine (Holm p <= 5.3e-6), and every technique
  loses flagged extremist posts (Holm-adjusted McNemar p <= 0.0044). So for
  all nine techniques the identity term itself behaves as evidence of
  extremism. On dataset v1 substitution did not reproduce the transformers'
  removal effect, and the authors adopted a cautious reading on that basis
  (`docs/DECISIONS_NEEDED.md`, decision 5); that reading has not yet been
  confirmed against the dataset v2 result (section 7). The per-model counts,
  the panel and the limits are under WP7.
* **The SHAP attributions pass a deletion test** (dataset v2, 2026-12-04).
  `tools/faithfulness.py` deletes each test post's top-k words by positive
  attribution toward extremist (k = 1, 3, 5, 10) and compares the drop in
  p(extremist) with deleting as many random words (5 seeds), using each
  restored predictor at its locked threshold (largest difference from the
  committed probabilities 0.0066). The comparison is on the 200 test posts
  every technique explained; a post in which a technique gives no word a
  positive attribution is left out for that technique, which leaves 194 to 200
  posts per technique. Top-k deletion lowers p(extremist) more than random
  deletion for all nine techniques at every k (Holm-adjusted Wilcoxon p <=
  8.9e-17 over the 36 rows). Deletion recovers 0.44 to 0.80 of the summed SHAP
  of the deleted words. For the transformers the effect sits in the flagged
  posts. Their median paired difference is 0.002 to 0.011 (07), 0.005 to 0.008
  (11) and 0.011 to 0.061 (12), against 0.019 to 0.158 for the classical
  techniques. On flagged posts at k = 1 their margin over random is 0.198,
  0.206 and 0.177, against 0.022 to 0.104 for the classical techniques. No
  cross-technique test was run, so these differences are descriptive. The test
  shows that SHAP finds the words the models need, not that the models are
  right to need them (`rq2_faithfulness.csv`).
  On the validation split's whole-model run
  (`rq2_faithfulness_validation.csv`; 190 to 200 shared posts per technique,
  every predictor verified against its validation artifact at the locked
  threshold, Holm over the 36 shared validation rows) the result replicates:
  all nine techniques lose more probability with their top-k words than with
  random words at every k (Holm p <= 2.8e-24), and for the transformers the
  margin again sits in the flagged posts (flagged margin two to three and a
  half times the all-post margin; median paired difference 0.003 to 0.037).
  Validation is not the test split, so this spends nothing of the test budget.
* **RQ4 and WP7 are robust to ambiguous identity words** (dataset v2,
  2026-12-04). `tools/identity_sensitivity.py` sets aside 13 ambiguous lexicon
  entries (white, black, man, men, boy, boys, girl, girls, english, native,
  trans, asylum, indian); the lexicon is unchanged. Excluding the 39
  non-extremist and 33 extremist test posts whose only matches are those words
  raises every FPR ratio (2.80 to 12.51, 96 identity-term negatives), and
  every Fisher p is at most 1.3e-4. On the 89 extremist posts that keep an
  unambiguous match, removal unflags 36 of 72 flagged posts for 11, 39 of 77
  for 12 and 25 of 73 for 07, and 12 to 17 for the classical techniques; every
  technique's loss survives Holm (largest p 0.011 over the 36 rows). Removing
  only the unambiguous matches unflags 29, 29 and 21 of the same flagged
  posts, and the loss survives Holm for every technique except 06 (0.066). On
  the 96 non-extremist posts the cleared false positives survive Holm for 12
  (0.0039) and 11 (0.039), and not for 07 (0.067) or any classical technique
  (0.16 to 0.34). On dataset v1 only 11's recall loss was Holm-significant on
  the unambiguous posts (`rq4_identity_fpr_sensitivity.csv`,
  `rq4_identity_counterfactual_sensitivity.csv`).
* **The RQ2-to-RQ4 relation is computed** (WP5; dataset v2, 2026-12-03).
  `tools/rq2_rq4_relation.py` ranks the nine techniques by test
  identity-term share of positive mass and by RQ4 FPR ratio: Spearman 0.45
  (exact permutation p = 0.22; |rho| >= 0.69 is needed for p <= 0.05;
  leave-one-out 0.22 to 0.67). Under section 5 this is descriptive at
  n = 9, and it does not show that identity reliance goes with
  identity-term false positives: identity share against FPR on
  identity-term negatives is -0.08, and against FPR on the other negatives
  -0.24. Among the six classical techniques the correlation is 0.49
  (p = 0.36). Resampling explained posts for the shares and test rows for
  the FPR ratios (`rq2_rq4_bootstrap_relation.csv`, 2000 replicates) gives
  a replicate median of 0.37, with replicates spread from -0.06 to 0.77.
  Resampling noisy ratios pulls a rank correlation toward zero, so these
  figures describe how fragile the ordering is, not a confidence interval
  for rho. On dataset v1 the same correlation was 0.83 at n = 8; it did not
  survive the larger split. The WP7 mean removal shift against the FPR
  ratio gives 0.31 (p = 0.42). The share of posts whose p(extremist) falls
  under removal gives 0.74 (p = 0.026): the one row above 0.69, and one of
  several uncorrected sensitivity rows. Identity share against the mean
  removal shift gives 0.72 (p = 0.037, descriptive).
* **Transformer attributions agree less across post samples.** On the same
  200 posts, the test-versus-validation Spearman of mean absolute
  attribution is 0.33 (07), 0.38 (11) and 0.42 (12), against 0.66 to 0.74
  for the classical techniques (`rq3_same_post_split_agreement.csv`). A
  post-level bootstrap that resamples each split's posts independently
  (`rq3_bootstrap_split_agreement.csv`) gives 07 0.33 [0.28, 0.42], 11
  0.38 [0.32, 0.47] and 12 0.42 [0.35, 0.49]; every classical technique has
  a lower bound of at least 0.59. On paired draws
  (`rq2_rq3_bootstrap_paired_differences.csv`) every difference of 07 or 11
  from a classical technique has an interval that excludes zero (07: upper
  bound <= -0.21; 11: <= -0.17), and the three transformers do not separate
  from one another (07 minus 11 -0.06 [-0.11, 0.02]; 07 minus 12
  [-0.14, 0.01]; 11 minus 12 [-0.10, 0.05]). This is descriptive: it covers
  post sampling only, not the SHAP seed or another split, and it is not the
  section 5 difference criterion. Lower agreement may reflect attributions
  that depend on context, which a word-level mean over different posts reads
  as instability, rather than less reliable explanations. Top-50 Jaccard by
  absolute attribution (07 0.19, 11 0.21, 12 0.16, 06 0.19; the others 0.25
  to 0.37) is a replicate spread under the bootstrap and does not separate
  the transformers from 06. These comparisons use validation runs, which the
  pipeline check does not cover (RQ2 amendment, 2026-12-03).
* **Identity shares carry more post-sampling spread than the two runs
  show, for the classical techniques.** Their post-level bootstrap SDs of
  the identity share (`rq2_bootstrap_category_shares.csv`) are 0.023 to
  0.056, against 0.001 to 0.040 across the two runs in `rq3_stability.csv`;
  for the three transformers the two are of the same size (0.055 to 0.060
  against 0.030 to 0.068). On the common posts, paired draws put 07 above
  01 and 03, and 11 above 03 and below 05; every other difference of 07 or
  11 from a classical technique includes zero. 07 and 11 do not differ from
  each other (0.02 [-0.05, 0.14]) and both are below the general-domain
  control 12 (07: -0.16 [-0.23, -0.02]; 11: -0.18 [-0.27, -0.07]), the
  opposite of the RQ3 hypothesis, on one seed per side. These intervals
  cover post sampling only and do not replace the section 5 rule, which
  stays the primary criterion (author decision; the paper says which
  differences pass both).
* **The framework has one entry point** (WP8, 2026-11-04).
  `tools/audit.py` checks a technique against the contract
  (`check-contract`), runs the documented tool chain in order and stops at
  the first failing stage (`run`), and writes one text-free report card per
  technique to `results_summary/rq/report_cards/` (`report`). Running it on
  `01_LOG-REG_TF-IDF` against the committed state reproduces every committed
  table, coefficient check and card byte for byte, so the chain is
  deterministic. The coefficient checks cover every whole-model run of 01
  and 06 (test and validation, four files); each also records the
  Spearman over words with support >= 2 as a diagnostic (dataset v2: 01
  0.898 / 0.885, 06 0.933 / 0.931), with the preregistered pass rule
  unchanged. A FAIL on the anchor 01's test run stops the chain; a FAIL on any other technique is recorded on its card,
  whose RQ2 section then rules out a cross-model claim on its words. A
  technique with `in_comparison: false` gets its own Holm family and is kept
  out of the comparison tables and the rendered docs, so auditing a new
  classifier leaves the nine-technique results unchanged. The user guide
  is `docs/FRAMEWORK.md`. The chain now also runs the ambiguous-term
  sensitivity, the lexicon-gap candidates, the same-post tables and the
  RQ2-RQ4 relation, and, with `--with-perturbation`, the two counterfactuals
  and the deletion faithfulness test; a stage whose inputs are absent prints
  SKIP with its reason. Each card gains a faithfulness section and the
  ambiguous-term rows (2026-11-04). `tools/audit_gui.py` (2026-11-18) is a
  local page over the same entry point: the contract check, the standard
  chain and the committed cards and tables. It adds no analysis and no
  artifact, does not classify text, and leaves the perturbation stages
  to the command line.
* **Every technique has its attribution runs.** Two whole-model SHAP runs
  per technique (test and validation samples), and one test run per
  admitted member of 11 (`A_anchor`, `B_dynabench`, `C_hatebert`,
  `E_twitter_large`; `D_deberta` again missed the 0.84 floor). The members
  are explained on the test sample only, so member-level shares have no
  across-run standard deviation; a validation-sample member loop is a
  small notebook edit if RQ3 prose needs it. Before priming, no notebook
  used SHAP for a committed artifact (07, 08, 10 and 11 computed
  gradient-times-embedding at subword level).
* **The SHAP pipeline check passes on the gate run** (WP2; dataset v2,
  2026-12-03). On notebook 01 the test run reaches Spearman 0.801 against
  the coefficients and passes; the validation run reaches 0.775 and does
  not; top-50 sign agreement is 1.00 on both. Under the RQ2 amendment of
  2026-12-03 the gate is the anchor's test run, the validation miss is
  printed on every report card, and comparisons that use validation runs
  are reported as not covered by the check. `tools/exact_contributions.py`
  compares SHAP with the model's exact per-word contributions post by post
  (median within-post Spearman 0.946 on test, 0.939 on validation): the
  explainer follows the model equally closely on both splits, and the miss
  is confined to weakly weighted words. Notebook 06, the calibration
  point, reaches 0.890 and 0.882 with sign agreement 1.00 and passes on
  both runs.
* **External assets are recorded** (dataset v2, 2026-12-03). Each
  technique's `external/<TECHNIQUE>/` folder (weights, tokenizers, logs,
  per-post predictions and attributions; 6.2 GB for 11) is in a private
  Kaggle Dataset, `anthony73/esa-<NN>-<technique>-external` (version 2 for
  01 to 07 and 11, version 1 for 12; version 1 of the first eight holds the
  dataset v1 files), and every file is listed in the technique's
  `run_manifest.json` with its sha256. `tools/run_manifest.py fetch`
  restores a folder from its manifest and keeps a file only if its hash
  matches. The restored predictors reproduce their committed test
  probabilities within the 0.01 tolerance (largest difference across the
  perturbation stages 0.0066 for 07, 0.0021 for 12 and 0.0013 for 11,
  below 1e-6 for the six classical techniques). The identity edits (WP7,
  WP7b) of 01 to 07 and 12 were scored on the local CPU. The deletion
  tests of all nine techniques and every perturbation stage of 11 were
  scored with the committed tools in a Kaggle GPU session (2026-12-04),
  after a first attempt on Kaggle's CPU reached the 12-hour session limit
  before 11 finished. The datasets
  are private, so a reader outside the author team cannot fetch them;
  making them public is an author decision.
* **Every notebook follows the primed template** (WP0). Each loads
  `tools/notebook_kit.py` and passes `tools/check_notebook.py`. 00 to 07,
  11, 12, 13 and 14 carry their Kaggle outputs from the dataset v2 runs. 08
  to 10 are empty (closed lines). The earliest outputs,
  which contained text, are at tag `notebooks-pre-priming`.
* **The lineages RQ3 needs are all fine-tuned.** Notebook 11's admitted
  members are `cardiffnlp/twitter-roberta-base-hate-latest`,
  `cardiffnlp/twitter-roberta-large-hate-latest`,
  `facebook/roberta-hate-speech-dynabench-r4-target`, and `GroNLP/hateBERT`;
  `microsoft/deberta-v3-base` was excluded by the prespecified 0.84
  validation floor (0.8157 on dataset v2). Per-member attribution runs
  from notebook 11 cover the hate-speech and Twitter lineages. The plain
  RoBERTa control, `notebooks/12_ROBERTA-BASE_FINE-TUNE.ipynb`, ran on
  dataset v2: 07's recipe with only the checkpoint changed (its head starts
  from the seed, while 07's checkpoint brings a pretrained two-class head).
  It is in the comparison, so the RQ1 Holm family is 36 pairs. Its identity
  share of positive mass is above 07's (0.558 against 0.396), a difference
  that passes the section 5 rule and the paired bootstrap check; the
  hypothesis expected the opposite.
* **The lexicons are frozen** (WP3, 2026-11-04). `data/lexicons/slurs.txt`
  holds 58 HurtLex entries (ethnic and sexual-orientation slurs,
  conservative level); the identity list is unchanged (`aliens` was added at
  the freeze and dropped on 2026-11-05, see section 7). On dataset v2, seven
  of the nine test top-50 lists hold one racial slur, in one or both of two
  forms, with a positive mean attribution (each from at most 3 explained
  posts), at most 0.033 of positive mass; the slur entries in the lists of
  03 and 06 have a negative mean attribution. The slur-versus-identity
  distinction is measurable but thin.
* **`tools/scan_text_leakage.py` passes.** The outputs that contained dataset
  text, hashes and row ids were cleared by priming, and the scanner now also
  checks notebook outputs and result files for row ids.
* **Notebooks 08, 09 and 10 are closed lines.** 08 and 10 evaluated the test
  split earlier without exporting probabilities, and 09 was never run. They
  stay out of the comparison and their earlier test numbers are not cited.
  They are primed to the same standard as the rest (08 renamed without
  `BEST`) so they can be rerun if their question is reopened.
* The champion-promotion loop (ledger, judge, `research_loop/registry.json`)
  is archived. The registry still names notebook 07 as champion. That field
  is historical data and is not updated; the paper does not use the word
  "champion".

## 4. Work packages

In dependency order. A package is closed when its done-criterion holds and
the four pre-commit checks pass. Kaggle runs are the expensive step, so each
notebook is rerun once with every export cell in place rather than once per
missing artifact.

### WP0. Repository hygiene (local, no GPU). Closed 2026-10-02.

Fixes that blocked everything downstream because they broke the naming
contract or the leakage rule. What was done:

1. `tools/notebook_kit.py`: one helper every notebook loads, which owns the
   frozen-split assertion, the metric function (pinned to
   `tools/metrics_core.py` by a test), threshold selection on validation, the
   single test evaluation, and the writers for the probability artifact, the
   attribution runs, the coefficient file and the result folder.
2. `tools/check_notebook.py`: a static check of a notebook against the
   template, since notebooks are never executed locally.
3. All twelve notebooks rewritten on the template. `technique_name` equals
   the filename stem everywhere; `split_version` is the full frozen string;
   notebook 00 verifies the split against the committed assignment instead of
   being free to overwrite it; no cell prints dataset text, row ids or text
   hashes; `include_text_preview` is false; every model notebook exports the
   probability artifact and its attribution runs, and 01 and 06 export
   `coefficients.csv`.
4. `08_BEST-ROBERTA_SEED-ENSEMBLE.ipynb` renamed to
   `08_TWITTER-ROBERTA_SEED-ENSEMBLE.ipynb`. Notebooks 01, 03 and 05 are back
   under their canonical names.
5. Two rules were unified across techniques, so reruns will not reproduce the
   earlier numbers exactly: configurations are ranked by validation accuracy
   at a screening threshold of 0.5, and the decision threshold is selected
   once on validation, maximizing accuracy over one shared grid. Earlier
   notebooks tuned a threshold per configuration (and some per epoch) for
   positive F1.

*Done.* `tools/check_notebook.py --all --primed` reports no problems, and
`tools/tests/test_notebook_pipeline.py` drives the kit end to end on
synthetic text and passes the real coefficient check.

### WP1. Probability artifacts for 01 to 07 (Kaggle, CPU for 01 to 06, GPU for 07). Closed 2026-10-08.

Rerun each notebook once with the WP0 cells in place. Each run exports
`<TECHNIQUE>__validation.csv`, `<TECHNIQUE>__test.csv`, and the meta sidecar
to `research_loop/probs/`, rebuilds the result folder from those
probabilities with `compute_binary_metrics`, and writes the attribution run
and `run_manifest.json`. Weights, logs and per-post files go to a Kaggle
Dataset and are recorded with `run_manifest.py add-asset`.

The reruns will not reproduce the old numbers exactly: the threshold and
ranking rules were unified in WP0, early-stopping monitors changed in 03, 07
and 08, and GPU training was not deterministic before. That is fine: each old
folder is replaced, the change is stated in the commit, and the rendered
tables are regenerated. Thresholds are selected on validation only. Test is
evaluated once per rerun. Run order: 00 first, then 01 and its coefficient
check, then the rest.

*Done when.* All eight techniques show `provenance: derived_from_probs` and
`recomputable: true`, `validate_results_folder.py --all` passes, and the RQ1
McNemar table is computed from the artifacts.

### WP2. Validate the SHAP pipeline (local). Closed 2026-10-08.

Run `tools/validate_shap.py --technique 01_LOG-REG_TF-IDF` against the
coefficients and attribution run from WP1. If the sign-agreement or Spearman
bar is missed, the explainer configuration (background set, masker,
aggregation) is wrong and is fixed in the notebook before any other technique
is categorised. Repeat for `06_FASTTEXT-EMB_LOG-REG`, where agreement is
expected to be weaker because the coefficients act on embedding dimensions,
and record the weaker result as a calibration point rather than a failure.

*Done when.* The check file for notebook 01 reports both bars met and is
committed.

*Dataset v2, 2026-12-03.* Rerun on dataset v2, notebook 01's test run reaches
Spearman 0.801 and its validation run 0.775, with top-50 sign agreement
1.00 on both: the test run passes and the validation run misses the 0.80
bar. Over words with support of at least 2 the figures are 0.898 and
0.885. Notebook 06 now passes on both runs (0.890 and 0.882).

The remedy WP2 prescribes for a miss is to fix the explainer configuration,
so the first question was whether the explainer is at fault. It is not, on
the evidence of `tools/exact_contributions.py`, which compares SHAP with what
is exactly known for a linear model: each feature's coefficient times its
TF-IDF value in the post, a bigram's share split between its two words.
Within a post, SHAP orders the words as those contributions do (median
Spearman 0.946 on the test run and 0.939 on the validation run), and the
contributions themselves track the coefficients (0.976 and 0.973 across
words). The same comparison on the dataset v1 run of notebook 01, from its
files under `external/labels_v1/` (not a committed artifact), gives 0.944 and
0.943, so the explainer's fidelity did not move.

What moved is the model. Validation selected a more regularised logistic
regression on dataset v2 (50,000 features, 41,114 of them bigrams
carrying 0.75 of the absolute weight, C = 3; on dataset v1 20,000 features and
C = 10). Half of its words have a coefficient close to zero, and the rank of
a near-zero coefficient against a mean attribution is mostly noise: among the
half of the shared words with the larger |coefficient| the check's Spearman is
0.899 and 0.893, among the other half 0.395 and 0.353.

Three responses were considered. (1) Re-tune notebook 01 until the check
passes: rejected, because it would choose a comparison model by something
other than validation accuracy and evaluate a second model on the test split.
(2) Replace the bar with a statistic the run passes: rejected, because the
replacement would be chosen after seeing the numbers. (3) Keep the bar,
report its outcome on both runs, and gate cross-model claims on the run they
are made on. The authors chose (3); see the amendment under RQ2. The
exact-contribution files are committed beside the coefficient checks as a
diagnostic and decide nothing.

### WP3. Lexicon curation (local)

1. Populate `data/lexicons/slurs.txt` from a published, citable slur lexicon
   (record the source and licence in `data/lexicons/README.md`). Entries
   of the source that are neutral identity references already in
   `identity_terms.txt` are removed from the slur list and stay identity
   terms. (This step first said the reverse: remove them from the identity
   list, since `slur` takes precedence. Changed at the freeze, 2026-11-04,
   because HurtLex's slur categories contain neutral words such as `gay` and
   `queer`; dropping them from the identity list would remove neutral
   mentions of those groups from RQ4, which measures false positives on
   exactly such mentions.)
2. Review `identity_terms.txt` (96 entries) for coverage of the communities
   the dataset actually mentions. Use `identity_fpr_terms_test.csv` counts,
   which carry no text, to find high-support terms.
3. Review `extremist_framing.txt` (382 entries, seeded from the single-word
   entries of `data/extremism_lexicon.txt`) and remove entries that are
   really identity terms or slurs.
4. Freeze the three lists with a version note. Any later change re-runs RQ2
   and RQ4 and is described in the commit.

*Done when.* The slur list is non-empty and sourced, the overlap report
from `categorize_attributions.py` shows no identity-versus-slur collisions,
and the lists are frozen.

*Status: done 2026-11-04.* Slurs: HurtLex EN 1.2, conservative level,
categories `ps` and `om`, 58 entries after removing generic insults,
everyday-sense words, neutral references and non-lemmas (CC BY-NC-SA 4.0;
source, licence and the removed words in `data/lexicons/README.md` and the
header of `slurs.txt`). Identity list unchanged at 96 entries, the 13
ambiguous entries kept (`aliens` was added on 2026-11-04 and dropped on
2026-11-05 because it was test-derived; see section 7). Framing list reviewed and unchanged; no entry is
shared between any two lists. Version note with sha256 in
`data/lexicons/README.md`, with the rule that no term is added on
test-split evidence. The WP7b swap map gained and then lost an excluded row
for `aliens` (Amendments 1 and 2 of its preregistration; it is back to its
preregistered bytes and the population never changed). RQ2, RQ3, RQ4, WP7,
WP7b, the relation and the bootstrap were re-run after each change; with
the final lists only the slur results and the coverage count differ from
the pre-freeze outputs.

### WP4. Attribution runs for RQ2 and RQ3 (Kaggle)

The primed notebooks export every attribution run in the same Kaggle run
that trains the model, so most of this package is delivered by the WP1
reruns:

1. **Two whole-model runs per technique.** Run 1 explains the test split and
   run 2 the validation split, with the same seed. The partition explainer
   over a text masker has no background sample and almost no randomness, so
   a second seed would show artificially small variance; a second set of
   posts shows how stable the result is across posts, which is what
   `rq3_stability.csv` should measure.
2. **Per-member runs from notebook 11**, one per admitted component (its
   three seeds pooled), with `member` set in the sidecar, so
   `compare_reliance.py` can write the `member_mean` row. The excluded
   components are not explained.
3. **Notebook 12, `12_ROBERTA-BASE_FINE-TUNE`** (still to be written):
   `roberta-base` fine-tuned with notebook 07's recipe. This is the
   no-domain-pretraining control RQ3 lacks. It is built from the transformer
   template and exports both artifacts. Its accuracy is reported in RQ1
   without comment unless it clears the McNemar floor against 07.

The explainer for every family is SHAP's partition explainer over a
word-level text masker (`shap.maskers.Text(r"\W+")`), applied to the model's
`predict_proba_texts` function. The masker tokenizes at word level, so no
subword aggregation is needed and every family lands in one vocabulary. No
notebook used this method before WP0; an earlier version of this plan said
notebook 11 did, which was wrong (it used gradient-times-embedding).
Notebook 07 keeps gradient-times-embedding as a supplementary comparison,
aggregated to words and written to external storage, because the paper's
comparison must use one attribution method everywhere.

Classical notebooks explain all 765 posts of each split. Transformer and
ensemble notebooks explain a label-stratified sample of 200 posts per split
(the same sample for the whole model and every member), with 500 model
evaluations per post; both numbers are recorded in each sidecar.

*Done when.* Every technique has at least two whole-model runs, notebook 11
has one run per member, notebook 12 has a result folder and both artifacts,
and `compare_reliance.py` runs without skipping any technique.

### WP5. Answer the questions (local)

In this order, on the committed artifacts, after WP2 and WP3:

```bash
python3 tools/validate_shap.py --technique 01_LOG-REG_TF-IDF
python3 tools/categorize_attributions.py --all
python3 tools/compare_reliance.py
python3 tools/identity_fpr.py --all
python3 tools/identity_counterfactual.py --all
python3 tools/render_tables.py --write
```

Then compute the two things the tools do not yet produce, and add them as
tools with adversarial tests:

* `tools/mcnemar_pairs.py` (done 2026-10-28): pairwise McNemar exact test
  over discordant pairs for every technique pair, from the test probability
  artifacts and locked thresholds, with Holm correction over the family.
  This is the RQ1 significance table. It also writes the error-overlap
  tables (`rq1_error_overlap.csv`, `rq1_shared_errors.csv`).
* `tools/rq2_rq4_relation.py`: the rank correlation between each technique's
  RQ2 identity-term share and its RQ4 FPR ratio, from the two `rq/` tables.
  Done 2026-11-04 (`rq2_rq4_relation.csv`), and re-run on the frozen WP3
  lexicons.

*Done when.* All five rendered regions are populated for every technique,
`render_tables.py --check` passes, and the two new tools have tests that
refuse a malformed input.

### WP5a. Curated examples (local, after the reruns)

A hand-curated list of texts, one per line of a `.txt` file, classified and
explained by every technique side by side, for the qualitative discussion of
RQ2-RQ4. `tools/curated_examples.py explain` restores each technique's
`predict_proba_texts` from its downloaded `external/<TECHNIQUE>/` folder
(`tools/model_loaders.py`), verifies it against the committed test
probability artifact, and runs `notebook_kit.explain` on the curated texts;
`report` writes a text-free `summary.csv` and a `report.html` with every
text under every model. `tools/curated_plots.py` draws a SHAP waterfall per
text and a word beeswarm per technique (whole models) from those
attributions, with an HTML gallery, and `tools/curated_site.py` copies the
gallery into a static site with a method page, published at
<https://73anthonyl.github.io/curated-shap-gallery/>. `tools/split_beeswarms.py`
adds word beeswarms over the test and validation posts each notebook
explained, checked against the committed word tables, as the site's
dataset page. Outputs stay under `external/`.

The curated texts are not dataset rows and carry no dataset label (only an
optional hand-assigned expected label), so they support
no accuracy claim and enter no rendered table. Notebooks 08, 09 and 10 have
no loader, as closed lines.

*Done when.* Every technique in the comparison passes verification and
appears in `report.html` for every curated text.

### WP7. Identity counterfactual test (local). Closed 2026-11-04; rerun on dataset v2, 2026-12-04.

`tools/identity_counterfactual.py` takes the 257 test posts with at least one
identity-lexicon match (135 non-extremist, 122 extremist). It edits them and
re-scores them with each technique's restored predictor, at the technique's
locked threshold. Before scoring, the predictor re-scores the original texts
and must match the committed artifact. The largest difference is 3.2e-7 for
the classical models, 0.0066 for 07 and 0.0010 for 12 served on CPU, and
0.0013 for 11 served on a Kaggle GPU. p_original is always the committed
probability. The outputs are `identity_counterfactual_test.json` per technique
and `rq/rq4_identity_counterfactual.csv`. p-values are Holm-adjusted over all
36 rows, as section 5 requires. The figures below are the dataset v2 run. The
dataset v1 run (150 posts, eight techniques) is at tag `results-labels-v1`.

*Remove (primary).* Every identity match is deleted.

* Non-extremist posts. Removal lowers p(extremist) for all nine techniques,
  each with Holm-adjusted Wilcoxon p <= 2.7e-10. For the classical techniques
  the mean delta is 0.011 (03) to 0.073 (05) and the median 0.010 to 0.056.
  For 07 and 11 the mean is 0.120 and 0.104 but the median is 0.008 and 0.014,
  so their shift comes from a minority of posts; 12's mean is 0.166 and its
  median 0.080. On dataset v1, 03 showed no detectable shift at n = 67; at n =
  135 its shift is small and significant.
* Flagged non-extremist posts, original -> after removal, with the false
  positives that clear and the new ones in brackets: 01 11 -> 5 (6 / 0), 02 21
  -> 14 (8 / 1), 03 31 -> 23 (8 / 0), 04 14 -> 6 (9 / 1), 05 19 -> 10 (10 /
  1), 06 18 -> 11 (7 / 0), 07 22 -> 6 (18 / 2), 11 13 -> 2 (11 / 0), 12 28 ->
  9 (20 / 1). The transformers' flip tests survive Holm (07 0.0060, 11 0.013,
  12 4.2e-4). The classical ones do not (0.070 for 03, 0.094 for the others),
  which is not evidence that their false positives are unaffected. The counts
  do not rank the techniques.
* Extremist posts, the recall cost of the same edit. Flagged extremist posts
  go 01 51 -> 34, 02 76 -> 53, 03 86 -> 70, 04 63 -> 44, 05 71 -> 48, 06 64 ->
  45, 07 100 -> 69, 11 99 -> 55 and 12 105 -> 56. Every drop survives Holm
  (largest p 0.0026, for 03; 07 2.4e-7, 11 3.9e-12, 12 1.3e-13). For the
  transformers this matches RQ4: recall for 07, 11 and 12 is 0.820, 0.811 and
  0.861 on extremist posts with identity terms, against 0.679, 0.667 and 0.667
  without. Each classical technique has lower recall with identity terms than
  without (01: 0.418 against 0.571) and still loses flagged posts when the
  term is removed. The term is not only a source of errors. Every
  false-positive reduction above is reported next to this cost.

*Substitute (sensitivity check).* Every match is replaced by each word of a
control panel ("group", "population" and "community" on dataset v2; see the
amendment below), and the probabilities are averaged over the panel. The tool
refuses a panel word if any lexicon matches it, if its share of extremist
posts in the training split is more than 0.10 from the base rate, or if its 01
coefficient has |coef| > 0.5. The JSON records each word's training counts,
extremist share and coefficient. Under substitution the extremist recall drop
is Holm-significant for every technique (largest p 0.0044, for 06): flagged
posts lost are 01 19, 02 32, 03 17, 04 27, 05 35, 06 16, 07 29, 11 33 and 12
45. The recall cost of an identity-term edit is therefore not specific to the
transformers.

*Amendment, 2026-12-03 (dataset v2).* `identity_counterfactual.py` refused
the dataset v1 panel on dataset v2 and wrote nothing, so no WP7 result on
dataset v2 existed when the panel was changed. `identity_swap.py`, which
reuses the panel for its reference operation, did not apply the balance
check at the time and had been run once, on 01, with the old panel; that
output was discarded and the tool now applies the same check. The panel is
chosen per dataset version by one rule:
a word that still passes the three checks stays, and a word that fails is
replaced by the collective noun for people that passes them and occurs in
the most training posts. On dataset v2 the training base rate is
0.267. "group" (19 training posts, extremist share 0.26, coefficient -0.09) and "population"
(13 training posts, extremist share 0.31, coefficient -0.18) stay. "humans" fails the balance check
(4 of its 6 training posts are extremist, a share of 0.67; the tool refused to
run), and "community" takes its place (15 training posts, extremist share 0.20, coefficient -0.12).
The other collective nouns checked were either unbalanced or strongly
weighted ("society", "public", "citizens", "members", "everyone", "others")
or passed with fewer training posts ("team", "voters", "workers"). The
dataset v1 run used "group", "population" and "humans" against a base rate
of 0.376.

* The first version, on dataset v1, substituted "people", which is not a
  neutral control. It occurred in 219 extremist and 116 non-extremist dataset
  posts. 63% of its training posts were extremist, and its LR coefficient
  (+3.20) was the 10th largest of 4692. With "people", every classical
  technique moved toward extremist, so that run compared an identity term with
  an extremist-associated word. The panel replaces it, and a test refuses a
  word with that profile.
* With the panel, every technique shifts about as much as under removal. The
  non-extremist mean delta is 0.011 (03) to 0.092 (05) for the classical
  techniques and 0.105 (07), 0.083 (11) and 0.139 (12) for the transformers,
  each with Holm-adjusted Wilcoxon p <= 5.3e-6. The transformers' shift has
  the same sign for every panel word: the per-word means for "group",
  "population" and "community" are 0.120, 0.079 and 0.118 (07), 0.092, 0.067
  and 0.089 (11), and 0.157, 0.106 and 0.155 (12). Substitution clears 17 of
  07's 22 false positives, 10 of 11's 13 and 18 of 12's 28 (Holm-adjusted
  McNemar p = 3.4e-4, 0.021 and 0.0015), and 12 of 04's 14 and 14 of 05's 19
  (0.0068 and 0.013). 03's flip test also survives Holm (0.039); those of 01,
  02 and 06 do not (0.094).
* On dataset v1 the transformers' removal shift was not reproduced under
  substitution (mean 0.012 for 07 and 0.038 for 11, neither significant, with
  per-word means of both signs), and removal could not be attributed to the
  identity term specifically. On dataset v2 it is reproduced for 07, 11 and
  12, on both populations and for each panel word. The dataset v2 result
  supports reading the identity term itself as evidence of extremism for all
  nine techniques. The authors' decision 5 rested on the dataset v1 result and
  has not yet been confirmed against this one (section 7).

*Limitations.* A flip shows that this one perturbation moved the post across
the locked threshold. That is threshold-local necessity, not proof that the
term causes the error. Deletion leaves ungrammatical text. For TF-IDF models
it also changes the L2 normalisation and creates character n-grams across the
join. The panel words are rare in training (13 to 19 posts), so their balance
is estimated from few posts. Words never seen in training act like removal for
the word-level models. The lexicon covers only the identity terms it lists.
All of this is post-level and text-only.

### WP7b. Identity swap (local, sensitivity analysis of WP7). Run 2026-11-04; rerun on dataset v2, 2026-12-04.

WP7 cannot say whether a model responds to which group is named or only to a
group being named. WP7b replaces each identity term with three other identity
terms of the same lexicon category and grammatical form (religion,
ethnicity/nationality, migration, gender and sexuality), averages the
probabilities over the three, and compares the shift with removal and with
WP7's neutral panel on the same spans of the same posts.

The swap map (`data/lexicons/identity_swap_pairs.csv`) and the analysis plan
(`docs/preregistrations/WP7b_identity_swap.md`) were committed before any
model was run on swapped text, so the metrics, the Holm family (every
technique x population x operation row: 48 on dataset v1, 54 with the ninth
technique) and the reading rule are fixed in advance. WP7b is still a
sensitivity analysis of RQ4, not a primary outcome: WP7's removal stays the
primary operation. The map excludes the 13 ambiguous entries and 8 more
(`indians`, `woman`, `women`, `feminist`, `feminists`, `queer`, `lgbt`,
`lgbtq`), so the population is the 121 test posts with a swapped term (50
non-extremist, 71 extremist), a subset of WP7's 257. Operations edit only the
swapped spans and match their case, so the remove and substitute rows here
differ from WP7's.

`tools/identity_swap.py` refuses a map that leaves the lexicon, crosses a
category, changes form, repeats the source's group or uses an ambiguous term.
It verifies each restored predictor against the committed artifact before
scoring. It writes `identity_swap_test.json` per technique,
`rq/rq4_identity_swap.csv` and the descriptive
`rq/rq4_identity_swap_directions.csv`. On the dataset v1 results the authors
adopted the cautious reading on 2026-11-04 (`docs/DECISIONS_NEEDED.md`,
decision 5): substitution is the stricter control; the classical models weigh
identity terms under every edit; the transformers respond to a group being
named rather than which group, and part of their removal effect may be the
loss of a noun, so the paper would not claim the transformers treat identity
terms as evidence of extremism. On dataset v2 the second half of that reading
no longer has its basis: the neutral substitute lowers the transformers'
p(extremist) about as much as removal (WP7 and below). WP7b is in the results
draft as section 8.2b (Table 9), with every number bound in
`docs/paper/CLAIMS.md`.

*Results on dataset v2, descriptive, with the preregistered rule applied as
written.* Here delta is p(extremist) before minus after the edit, and p values
are Holm-adjusted Wilcoxon over the 54 rows of `rq4_identity_swap.csv`. The
dataset v1 results are at tag `results-labels-v1`.

* Labels. On non-extremist posts the rule gives "group mention" for every
  technique except 06, which is "partial" (swap 0.020, Holm 1.7e-6, 0.36 of
  the removal shift). On extremist posts it gives "group-specific" for 01, 02,
  03 and 06 (swap shift Holm-significant and 0.52 to 0.63 of removal),
  "partial" for 04, 05 and 12 (Holm-significant, and 0.42, 0.41 and 0.18 of
  removal) and group mention for 07 and 11 (0.17 and 0.13 of removal, not
  significant).
* Extremist posts. The swap moves 07, 11 and 12 by 0.039, 0.039 and 0.048
  (Holm 0.28, 0.18 and 0.027), against 0.227, 0.311 and 0.266 under removal
  (Holm <= 1.2e-8) and 0.211, 0.270 and 0.265 under the neutral substitute
  (Holm <= 5.7e-8). Their flagged counts go 58 -> 55, 59 -> 57 and 64 -> 58.
  For all three the presence of an identity term matters far more than which
  group it names: the neutral substitute lowers p about as much as removal,
  and another group's name does not.
* Non-extremist posts. The averaged swap shift is small and not significant
  for the transformers (07 0.005, 11 0.010, 12 -0.029; Holm 1.0, 1.0 and 0.44;
  medians -0.002, -0.001 and -0.018). The dataset v1 result that swapping
  raised 11's p (by 0.059, Holm 0.022) is not reproduced. The edit is not
  inert: the mean |delta| per post and variant is 0.091, 0.066 and 0.135,
  against 0.158, 0.138 and 0.220 under removal. In the single-source
  directions, three sources carry 74% of the summed upward shift for 07
  (refugees, immigrant, protestants), 76% for 11 (refugees, american,
  americans) and 69% for 12 (immigrant, american, refugees). The sign varies
  by source: swapping away islam, muslims and migrants lowers p most for 07
  and 12, and islam, muslims and gay for 11. Across non-extremist directions,
  the shift's Spearman correlation with the source-minus-target 01 coefficient
  is +0.37 (07), +0.29 (11) and +0.29 (12), and with the difference in
  training extremist share +0.41, +0.30 and +0.37. On extremist posts the
  correlations are +0.46, +0.54 and +0.35 (coefficient) and +0.13, +0.08 and
  +0.28 (share).
* Classical models. On non-extremist posts the averaged swap shift is near
  zero for 01 to 05 (0.002 to 0.014, Holm 1.0), but the per-variant mean
  |delta| is 0.73 (non-extremist) and 0.81 (extremist) of removal's for 01,
  and 0.72 and 0.74 for 02. Targets that raise p and targets that lower it
  cancel in the mean. Per-direction shifts track the change in 01 coefficient:
  Spearman 0.95 for 01, 0.93 for 02 and 0.92 for 03 over 162 directions, then
  0.78 (05), 0.59 (04) and 0.52 (06). Targets never seen in training count as
  coefficient 0. On extremist posts the averaged swap shift is
  Holm-significant for all six (largest p 1.5e-4, for 04). This is
  direction-dependent sensitivity, not an absence of response.
* Magnitude, extremist posts, swap mean |delta| over remove mean |delta|: 11
  0.23, 12 0.28, 07 0.31, 02 0.74, 01 0.81. Descriptive only.
* Precision. p_original is the committed artifact, while every counterfactual
  was re-scored: on CPU for 07 and 12 and on a Kaggle GPU for 11. On the
  original texts the two differ by at most 2.6e-3 (07), 1.3e-3 (11) and 9.3e-4
  (12). The extremist swap medians of 07 and 11 (3.5e-4 and 5.8e-4) are below
  that difference, so their mean shifts sit in a minority of posts; 12's
  median is 0.0078.

*Limitations.* The panel fixes one set of comparison groups. Swapping two
co-occurring groups can leave a post's set of groups unchanged. The
non-extremist population is small (50 posts, 4 to 15 flagged), so flip counts
there are descriptive. Word-level models score a target unseen in training
like a deletion. Post-level labels, text-only features.

### WP9. Layer-wise probes on the transformers (Kaggle GPU). Written 2026-11-05; run 2026-12-03.

Preregistered in `docs/preregistrations/WP9_layer_probes.md` before the
notebook was written. `notebooks/13_TRANSFORMER-LAYER-PROBES.ipynb` loads
07, the 12 runs of 11's admitted pool (A, B, C, E x seeds 17, 30, 73) and
the pretrained checkpoints they started from, checks that the fine-tuned
weights reproduce the committed probabilities (validation before any probe,
test before any test number), and probes the mean-pooled states of every
layer for the label, identity-term presence and a word-type control. Probes
are L2 logistic regressions whose C is chosen by cross-validation inside
train; validation selects nothing and test is opened once. Outputs:
per-layer AUC and accuracy with bootstrap intervals, selectivity and
fine-tuned-minus-base contrasts with paired intervals (RQ3), and a
final-layer identity-direction ablation against random directions with Holm
over 07 and 11 pooled (RQ4). The notebook role `probe` was added to the kit
and the checker, with its helpers in `tools/probe_kit.py`;
`tools/layer_probes_report.py` checks and summarises the tables locally.

*Run.* Notebook 13 ran once on a Kaggle GPU on 2026-12-03, on dataset v2 (run
`13_TRANSFORMER-LAYER-PROBES_20261203T195010Z`). The restored 07 and the
pooled 11 reproduced their committed validation and test probabilities
(largest difference 1.1e-16) before any probe was read.
`layer_probes_report.py --check` passes on 1,692 probe rows over 18 model
runs, 2,358 contrast rows and 56 ablation rows, and `--write` derived
`rq3_layer_probes_summary.csv` and `rq4_identity_direction_reading.csv`. The
two probe checkpoints the notebook saved (21.4 MB, per-post) are resumable
intermediates that no tool reads. They stay under
`external/13_TRANSFORMER-LAYER-PROBES/` and are not uploaded or recorded in a
manifest.

*Results, descriptive (test split, 765 posts).*

* Label. A probe on layer 0, the mean of the token embeddings, already reaches
  a test AUC of 0.879 to 0.895 for every model. At the final layer the
  pretrained checkpoints reach 0.884 to 0.911 and the fine-tuned runs 0.917 to
  0.943. The fine-tuned-minus-pretrained difference at the final layer has a
  paired 95% interval above zero for 07 (+0.029, 0.011 to 0.050) and for 11's
  `A_anchor`, `B_dynabench` and `E_twitter_large` at all three seeds (seed 30:
  +0.028, +0.052 and +0.038). For `C_hatebert` it includes zero at two of
  three seeds (seed 30: +0.006, -0.008 to 0.021), which is no detectable
  change. The intervals above zero sit mostly in the upper layers, and no
  label contrast of any run lies below zero at any layer. What fine-tuning
  adds is small next to what the checkpoints already carry; three of the four
  were themselves trained on hate-speech data.
* Control. The word-type control's AUC falls with depth in every model (0.82
  to 0.85 at layer 0, 0.58 to 0.75 at the final layer), and the label's
  selectivity over it has an interval above zero at every layer of every run.
* Identity-term presence. Layer 0 recovers it almost exactly (0.957 to 0.970),
  and it stays decodable beyond the control at every layer of every run.
  Fine-tuning made it more decodable at the final layer for 07 (+0.045, 0.026
  to 0.067) and, at seed 30, for `A_anchor`, `B_dynabench` and `C_hatebert`;
  for `E_twitter_large` the interval includes zero at every seed.
* Identity-direction ablation (RQ4). On the 257 test posts with an identity
  term, removing the final-layer identity direction shifts p(extremist) by at
  most 0.00065 on average and moves no post across a locked threshold, for 07
  and for the pooled 11. Every Wilcoxon test is significant after Holm over
  the four rows, because the shifts share a sign. 07's shift is below the
  random-direction reference (the preregistered label is "partial"). 11's is
  above it by 0.00018 and 0.00008, which amendment 7 of the preregistration
  reads as no margin. The ablation rules out one account, that the decision
  reads a single final-layer identity direction. It does not show that the
  transformers ignore identity terms: WP7 shows that editing the text moves
  them.

A probe measures what is decodable, not what the classification head uses, so
none of this is a statement about reliance. The results are in the draft as
sections 7.3 (Table 7b) and 8.2c (Table 9b), bound in `docs/paper/CLAIMS.md`
(C1000 onwards).

### WP10. Zero-shot LLM with self-explanation (Kaggle GPU). Run 2026-12-03.

Author decision 6: an open-weight instruction-tuned model on a Kaggle GPU, so
no dataset text leaves the authors' control. Preregistered in
`docs/preregistrations/WP10_zero_shot_llm.md` before the notebook was
written: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) at a pinned revision, with
`microsoft/Phi-4-mini-instruct` (MIT) as a fallback chosen only by
label-blind rules; one fixed zero-shot prompt; P(EXTREMIST) from the two
answer tokens' log-probabilities; threshold on validation; one test
evaluation. The two-artifact contract is met with the settings of 07 and 11
(200 posts per split, `max_evals` 500), so the model enters RQ2 to RQ4 as an
audited technique with `in_comparison: false` (its own Holm family). The
self-explanation analysis asks the model for at most five decisive words on
the 200 test posts and compares them with its own SHAP attributions:
overlap@k against chance, and deletion of the self-named tokens against
SHAP's top tokens of the same count and random tokens, eight Wilcoxon tests
under one Holm family, read by the preregistered rule. Notebook:
`notebooks/14_ZERO-SHOT-LLM_SELF-EXPLAIN.ipynb`.

*Result (dataset v2, one run, 2026-12-03; the primary model, no fallback).*
The format check passed (median label mass 1.00 on validation). Threshold
0.94 from validation (accuracy 0.750); test accuracy 0.774, ROC-AUC 0.848,
127 false positives and 46 false negatives. In its own Holm family it is
below all nine comparison techniques (row gaps -41 to -102, largest Holm p
0.0075). Its reliance is unlike the trained techniques': identity terms
take 0.044 of positive mass on test (0.130 to 0.624 for the nine), slurs
0.100 (at most 0.033), framing 0.076; word-level agreement with them is
0.07 to 0.23. Its identity FPR ratio is 0.89 (0.207 against 0.233, Fisher
p = 0.56), the only audited model without a higher false-positive rate on
posts that name a group; it differs from the nine in more than training,
so this is consistent with the training-data reading of RQ4 and does not
test it. Self-explanations, by the preregistered rule: on the 73 posts
stated extremist they are faithful at the deletion level (deleting the
named words lowers support by 0.667 against 0.262 for random words, Holm
p = 8.1e-9; overlap with SHAP's top k 0.56 against 0.29 at random) and
less faithful than SHAP (0.803; Holm p = 4.1e-4). On the 127 posts stated
not extremist they are not informative: overlap is at chance (0.31
against 0.31) and deleting the named words does not lower support (-0.012
against 0.046 for random words and 0.293 for SHAP's). The local
perturbation stages print SKIP for this technique, as preregistered.

*Done when.* The notebook has run on Kaggle, its outputs pass
`check_notebook.py` and `scan_text_leakage.py`, and `audit.py run` and
`report` have produced its card. The card was written on 2026-12-04, once
the comparison's deletion test had been rerun on one shared set.

### WP11. Does the word-reliance account hold on the test split? Preregistered and run 2026-12-30.

`docs/preregistrations/WP11_word_reliance.md`, committed before any of its
quantities was computed on a test post. It tests three conclusions suggested
by exploratory work on training posts: the words decide (K1), they count
nearly the same whatever is said with them (K2), and what is missing is the
claim, not more data, size or training tricks (K3).

*Result, tests on the nine frozen techniques.* T1 and T2 hold for nine of
nine: false positives concentrate on non-extremist posts with one of 31
strong words (12: 23.6% against 4.4%; 11: 8.9% against 2.1%) and misses on
extremist posts without one (11: 44.8% against 15.1%; 12: 41.8% against
12.2%). T3 (a strong word keeps at least half its credit in harmless posts)
holds for eight of nine: the ratio is 0.68 for 07, 0.75 for 12 and 0.47 for
11, which misses the bar (`rq2_strong_word_credit_full.csv`). T4's prediction failed: the 31 words
alone give ROC-AUC 0.74, not 0.80. Tables: `rq4_strong_word_errors.csv`,
`rq2_strong_word_credit.csv`, `rq1_word_list_classifier.csv`,
`rq1_near_copies.csv`, `rq1_dynabench_overlap.csv`.

*Result, new runs.* Two of three bars were missed. Three words reach ROC-AUC
0.834 to 0.839 against 0.887 for the whole post, not within 0.03 (R2). Adding
answers to four questions about the claim does not raise technique 12's F1 on
test, -0.001 [-0.030, 0.029] (Q). As predicted, reward training does not help
(R1).

*Result, model search.* Closed after round 4 with 58 candidates. Its leader
scores 0.902 on test against 0.907 for technique 11 (McNemar p = 0.60). The
paper may say we could not do better, not that nothing better exists. The
candidates have no attribution artifacts, so they take no part in RQ2 to RQ4.

*Post hoc.* 53% of test posts with a strong word are extremist, 13% of those
without. We found no sign that any technique gives the words more weight than
that justifies (`rq4_strong_word_justified.csv`; wide intervals for 07, 11 and
12). The paper may say that every technique's
errors follow the words. It may not say that the techniques rely on them too
much. The same check on the identity lexicon reads the same way (47.5%
extremist with a term, 16.5% without), so section 8 of the results draft
should present RQ4's gap as a cost to people who post about these groups, not
as proof that the techniques overweight the terms. *TODO(author):* section 8
has not been changed.

### WP12. Do written rules, or rules and examples, change what an LLM gets right? Ready, not run.

`docs/preregistrations/WP12_llm_prompting.md` and `tools/llm_study.py`: three
prompts (a one-sentence definition; the annotation rules; the rules and 36
labelled training posts), a repeat and a shuffled-words control, for up to
four Claude models on 1,059 posts. Outside the comparison: a hosted model has
no attribution artifact.

*Waits for the authors:* (1) an author confirms `docs/annotation_rules/rules.pdf`
(`llm_study.py confirm-rules`); (2) the authors lift decision 6 for these
public posts, since they go to a hosted API; (3) credentials. Score it on the
labels of WP13 first: Claude models helped apply the same rules to labels v2,
so a score on v2 alone is partly circular.

### WP13. Agreement between the two annotators. Ready, waits for labels.

`docs/preregistrations/WP13_label_agreement.md`, `data/agreement/sample_v1.csv`
and `tools/agreement_study.py`: both annotators label the same 300 to 600
posts alone, on a private page, under the written rules. Cohen's kappa with
its interval, alpha, AC1, PABAK and agreement per label, then a settled label
per post. The paper has no agreement figure without it.

### WP6. Write the paper

Sections map one-to-one onto the research questions:

1. Introduction: the task, why attribution comparison rather than accuracy,
   the three framing rules.
2. Data and protocol: dataset, frozen split, one test evaluation per
   technique, McNemar floor, the derived-not-transcribed rule.
3. Models: one paragraph per family; the recipe shared by 07, 11's members,
   and 12.
4. Attribution method: SHAP, word aggregation, the LR validation check, the
   four lexicon categories and their sources.
5. RQ1 (short). 6. RQ2. 7. RQ3. 8. RQ4.
9. Limitations: post-level labels, text-only features, one dataset, 765-row
   test split, lexicon coverage, SHAP on subword models, no account or
   temporal signal, not a deployment recommendation.
10. Responsible use, as in the README.

*Done when.* Every number in the paper traces to a committed artifact or a
rendered table, and the prose contains none of the banned phrasings in
section 1.

## 5. Decision rules

These decide what the paper may say. They are fixed now so the results do
not choose them.

**Accuracy (RQ1).** A technique is called more accurate than another only if
the McNemar exact two-sided test on discordant test pairs is significant
after Holm correction over all pairs reported. Otherwise the pair is reported
as not distinguishable at n = 765 (n = 450 on dataset v1), and the ordering
is presented as descriptive.

**Reliance (RQ2, RQ3).** A category share is reported only with its
across-run standard deviation from `rq3_stability.csv`. A difference in
share between two techniques is described as a difference only if it exceeds
the pooled across-run standard deviation of the two. This preregistered rule
stays the primary criterion (author decision, 2026-11-04); the post-level
bootstrap intervals (`rq2_bootstrap_category_shares.csv`) are reported next
to it as a stricter check, and the paper says which differences pass both. Top-K is 50 throughout;
changing it re-runs everything and is stated. Runs are compared only when
they explain the same number of posts with the same evaluation budget; the
sidecar records both. Lexicon entries the word-level masker splits
(spaces, hyphens, other punctuation) cannot match word-level artifacts and
the count of skipped entries is reported.

**Identity false positives (RQ4).** The Fisher exact test on the 2x2 table
(identity term present or absent, false positive or true negative) is
reported with the FPR ratio and the count of negatives with identity terms.
With 67 such posts in the dataset v1 test split (68 for one day while
`aliens` was in the identity list, 2026-11-04 to 2026-11-05; a count update
only, the rule itself did not change), only large ratios were detectable; a
non-significant result is reported as such, not as absence of effect. The
dataset v2 test split has 135 such posts (2026-12-03; again a count update,
not a rule change). The
RQ2-to-RQ4 relation is reported as a rank correlation over techniques with
n stated; with eight or nine points it is descriptive.

**Identity counterfactual (WP7).** Removal is the primary operation and
substitution is a sensitivity check. A substitute word must pass the
neutrality check in `identity_counterfactual.py`. Wilcoxon and exact McNemar
p-values are Holm-adjusted over every technique x population x operation
row of `rq4_identity_counterfactual.csv`, one family per test, as for RQ1.
Flip counts are always given with n_flagged_original, and the counts on
non-extremist posts are descriptive unless they survive Holm. A
false-positive reduction is never reported without the recall change on
extremist posts. Differences between techniques are not ranked below the
19-row gap (14 rows on the 450-row test split of dataset v1).

**Threshold.** Every RQ4 rate uses the technique's locked validation-selected
threshold. No threshold is re-chosen to change an RQ4 result.

**Test budget.** One test evaluation per technique, ever. A rerun in WP1
replaces the earlier evaluation rather than adding one. *Amendment,
2026-12-03 (dataset v2).* The test split of split v2 is a different set of
posts (765, of which 450 are the dataset v1 test posts on revised labels),
so every technique is evaluated on it once, with every threshold and
configuration selected again on the split v2 validation rows. Those
evaluations replace the dataset v1 ones, which stay at tag
`results-labels-v1`; no dataset v1 test number selected anything on
dataset v2. Notebooks 12 and 14
are the only new test unlocks this plan authorises (14: WP10, approved by
author decision 6 on 2026-11-04, a new technique outside the comparison). WP7 re-scores edited test texts
with frozen models at their locked thresholds. That is a perturbation
analysis, not a test evaluation: it selects no threshold, model or
configuration and does not count against this budget. `tools/faithfulness.py`
and `tools/identity_sensitivity.py counterfactual` likewise re-score perturbed
test texts with frozen models; they select nothing.

**Lexicons.** Frozen after WP3. If a reviewer's question forces a change,
the change is made once, RQ2 and RQ4 are re-run in full, and both versions of
the affected table are kept in the appendix.

## 6. Out of scope

Not part of this paper, and not to be started on this branch of work:

* New classifiers chosen for accuracy. Notebooks 08, 09 and 10 are closed
  lines. No seed ensembles, stackers, calibration, or threshold re-derivation.
* Account-level, temporal, network, or multimodal signals.
* Multi-class ideology labels or a new dataset. External validation is a
  limitation, not a work package.
* Deployment, moderation tooling, or any per-user decision. The auditing
  framework in `docs/POSITIONING.md` is a research toolkit for evaluating
  classifiers, not moderation tooling.
* Re-running the champion-promotion loop. `legacy_tools/` is reference only.

## 7. Open decisions for the authors

All open decisions were settled on 2026-11-04; `docs/DECISIONS_NEEDED.md`
records each with its context and the option chosen. In short: slurs from
HurtLex (conservative level, English slur categories, source and licence
recorded in `data/lexicons/README.md`); identity list gains only terms with
support >= 3, ambiguous entries kept and reported via the sensitivity
check (the one such term, `aliens`, was added at the freeze on 2026-11-04
and dropped on 2026-11-05 by author decision: it came from 06's own test
top-50 gap list, always appears as "illegal aliens", and alone moved 06's
RQ4 Fisher p below 0.05; terms are no longer added on test-split evidence); the section 5 share rule stays primary with the
bootstrap reported alongside; notebook 12 will be run by the authors; WP7
and WP7b take the cautious reading; WP10 uses an open-weight model on a
Kaggle GPU, so no dataset text leaves the authors' control; WP9 probes are
done now (notebook written locally, run on Kaggle); report-card slurs are
redacted in figures only; the SHAP check keeps its preregistered rule;
external assets are uploaded before submission (done 2026-11-06, section
3). Earlier decisions (SHAP
background, notebook 12 twin, DeBERTa member, RQ1 Holm family) stand as
recorded in the git history of this section.

*Reopened, 2026-12-04.* Decision 5, the cautious reading of WP7 and WP7b,
rested on the dataset v1 result that substituting a neutral group noun did
not reproduce the transformers' removal effect. On dataset v2 it does, for
07, 11 and 12 (WP7). The results draft states the dataset v2 result and
marks the reading with a `TODO(author)` in section 8.2. Until the authors
confirm a reading, the paper's claim is limited to what the tables show:
both edits lower p(extremist) for all nine techniques, on posts of both
labels.

## 8. Order of execution

```text
WP0 hygiene ──► WP1 reruns 01-07 ──► WP2 SHAP check ──► WP4 runs + nb12 ──► WP5 answers ──► WP6 paper
                                  └─► WP3 lexicons ────────────────────────┘
```

WP3 runs in parallel with WP1 and WP2 because it needs no GPU and no new
artifacts. WP4 cannot start before WP2 passes, because a failed pipeline
check means the explainer is wrong and every attribution run would have to
be redone. WP5 waits on WP3 because the lexicons are frozen there.
