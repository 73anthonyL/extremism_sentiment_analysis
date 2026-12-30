# Paper positioning

Written 2026-11-04. This document sets out what the paper contributes and how
the work is presented. `docs/RESEARCH_PLAN.md` still holds the research
questions, work packages and decision rules; this document decides how they
are framed and what counts as future work. The framing rules in section 1 of
the plan still apply: extremism detection is not unexplored, labels are
post-level and text-only, and "better" requires a McNemar-significant gap.

## 1. The three contributions

The paper makes three claims, in this order.

**C1. An open auditing framework for text-based extremism classifiers.** It is
a protocol plus a toolkit, not a moderation product. Papers usually present
this kind of contribution as "we release the framework, here is its contract,
here is how a new model is added, here is what it reports". Section 2 below
gives the contract. The usability case is for a researcher who has a new
classifier and wants to know three things before trusting it: whether it is
measurably more accurate than existing models, what it relies on, and whether
that reliance shows up as false positives on benign posts that mention a
community. The framework answers all three from two exported files, with no
need to re-run the other models.

**C2. What explanations tell us about detection.** These are the findings RQ1
to RQ4 produce when the framework is applied to nine techniques, from TF-IDF
linear models to a pooled transformer ensemble. The claims are about
detection, not about SHAP itself:

* which accuracy gaps are real at n = 765 (RQ1: 11 of 36 pairs after Holm),
* which words the families share and which they do not (RQ2: three words are
  in every technique's top 50, and agreement between families is 0.2 to 0.3),
* whether pretraining or pooling changes that reliance (RQ3), and
* whether identity terms cause false positives. RQ4 reports the correlation;
  the identity counterfactual test (WP7 below) checks whether the identity
  term itself is the cause.

*Added 2026-12-30 (WP11).* Three findings lead C2. Each carries its status,
because they are not equally well supported:

1. Every technique's errors follow a short list of strong words: false
   positives where one is present, misses where none is. Preregistered, on
   test, nine of nine.
2. The words are good evidence on this dataset, and we found no sign that any
   technique gives them more weight than the labels justify (the intervals
   for 07, 11 and 12 are wide). So "the models rely on key words" is
   a finding, and "the models rely on them too much" is not. Post hoc, on
   test. Reward training did not reduce the errors either (preregistered, on
   training posts).
3. More accurate models clear harmless posts that contain a strong word, but
   at equal recall they still miss extremist posts without one twice as often
   as those with one. Exploratory, on training posts.

Whether the claim a post makes is the missing evidence is open. Adding
answers about target, stance and claim did not raise F1 on test. WP12 tests
the same idea with language models that are given the written rules.

**C3. Why the task is hard, and what would move it.** This is a section of the
paper built from evidence the framework produces, not a list of wishes
(section 4).

## 2. The framework contract (C1)

Every model must meet one contract. This is the existing CLAUDE.md rule,
restated as the interface a new user follows:

| A model must provide | Format | Checked by |
|---|---|---|
| Validation and test probabilities on the frozen split | `research_loop/probs/<TECHNIQUE>__{validation,test}.csv` | `probs_artifact.py`, `validate_results_folder.py` |
| A threshold locked on validation | `results_summary/<TECHNIQUE>/best_config.json` | `validate_results_folder.py` |
| Word-level SHAP runs on test and validation posts | `attributions/<run_id>.csv` with its sidecar | `attributions.py` |
| A restorable `predict_proba_texts` (for counterfactual and curated tests) | `external/<TECHNIQUE>/` | `model_loaders.py`, checked against the test artifact |

For a model that meets the contract, the framework produces:

| Stage | Tool | Answers |
|---|---|---|
| Sanity | `validate_shap.py` (linear models) | Does the explainer recover the known coefficients? |
| RQ1 | `mcnemar_pairs.py` | Is this model measurably different from the others? |
| RQ2 | `word_agreement.py`, `categorize_attributions.py` | What does it rely on, and does anything else rely on it too? |
| RQ3 | `compare_reliance.py` | Are those words stable across post samples? |
| RQ4 | `identity_fpr.py`, `identity_counterfactual.py` | Do identity terms produce false positives, and do they cause them? |
| Inspection | `curated_examples.py`, `curated_site.py` | How does the model behave on hand-picked texts? |
| Hygiene | `scan_text_leakage.py` | Can the outputs be published without dataset text? |

The framework has three properties to stress in the paper:

* **Derived, not transcribed.** Every number is recomputed from probabilities.
* **Text-free outputs.** Every committed output passes `scan_text_leakage.py`, so results can be shared even where the posts cannot.
* **Adversarial tests.** Each tool refuses at least one specific malformed input.

How to audit a new classifier (WP8, closed 2026-11-04): `docs/FRAMEWORK.md`.

## 3. The four candidate end goals, assessed

| Goal | Verdict | Reason |
|---|---|---|
| 1. Higher accuracy from a 5k dataset | **Future work, not an end goal of this paper** | This contradicts the thesis (an explainability study, not a better classifier) and plan section 6 (no new dataset). Its real value is statistical: a test split of about 750 rows would lower the McNemar floor and let more of RQ1's gaps resolve. State that in C3. |
| 2. Internal neural-network analysis | **Adopt as one bounded package (WP9) if a GPU run is available** | The likely meaning is mechanistic or representation-level interpretability: linear probes on each layer's hidden states for "extremist" and "identity term present", and identity-direction ablation. It complements SHAP, which only sees inputs and outputs, and it asks a sharper RQ3 question: at which layer does identity information become predictive of the label? It needs the transformer weights (already in `external/`) and a frozen-split probe protocol. |
| 3. Zero-shot or few-shot LLMs with self-explanation | **Adopt as a comparison point (WP10), with a data caveat** | An instruction-tuned LLM classifies the test split zero-shot and names the words it relied on. Two questions follow: does its accuracy clear the McNemar floor against 07, and do its self-explanations agree with its own SHAP attributions (faithfulness)? A probability artifact is needed (use label-token log-probabilities), and so is a word-attribution artifact, or it cannot enter RQ2 to RQ4. Sending dataset text to a hosted API is a data-sharing decision for the authors. An open-weight local model avoids it. |
| 4. A framework for others | **Adopt as C1** | Most of it exists already (section 2). It needs packaging (WP8), not new research. |

## 4. Why the task is hard (outline for the C3 section)

Each item cites the artifact that shows it.

1. **Small test splits hide real differences.** At 765 test rows a gap needs
   about 19 rows to clear McNemar before correction, and 11 of 36 pairs
   clear it after Holm (`rq1_mcnemar_pairs.csv`): the pooled ensemble
   against each classical technique, and the single transformers against
   some of them. The three transformer techniques are not resolved from one
   another (gaps of 5, 17 and 22 rows), and no pair of classical techniques
   is. More labelled data mainly buys statistical resolution.
2. **Some errors are shared by every model.** 21 test posts are wrong for
   all nine techniques, 17 of them extremist (`rq1_shared_errors.csv`).
   This points at label ambiguity or signal the text does not contain. That
   fits the post-level, text-only limitation.
3. **Identity terms raise every model's score, on benign and extremist
   posts alike.** Every technique has a higher FPR on benign posts that
   mention a community (`rq4_identity_fpr.csv`: ratios 2.4 to 9.9 on 135
   such posts, every unadjusted Fisher p at most 0.0004, all nine below
   0.001 after Holm over the nine tests). Setting aside 13 ambiguous
   identity words raises every ratio (2.8 to 12.5;
   `rq4_identity_fpr_sensitivity.csv`). In the counterfactual test (WP7),
   removing the term lowers p(extremist) on those posts for all nine
   techniques, and the cleared false positives survive Holm for the three
   transformers (18 of 22 for 07, 11 of 13 for 11, 20 of 28 for 12). The
   same edit also unflags extremist posts, and that loss is
   Holm-significant for every technique, on all 122 posts and on the 89
   that keep an unambiguous match
   (`rq4_identity_counterfactual_sensitivity.csv`). The stricter
   substitution control (a neutral group noun in place of the term) gives
   the same picture for every technique, including the transformers
   (`rq4_identity_counterfactual.csv`). So the identity term itself behaves
   as evidence of extremism for all nine models, and removing it trades
   false positives for recall. Swapping the term for another group's name
   barely moves the transformers on extremist posts, so they respond to an
   identity term being present rather than to which group it names
   (`rq4_identity_swap.csv`). On dataset v1 substitution did not reproduce
   the transformers' removal effect; the reading adopted then (author
   decision 5) awaits the authors' confirmation on dataset v2.
   At the point estimates, the identity-share ranking of the nine
   techniques is only weakly related to their FPR-ratio ranking (Spearman
   0.45, n = 9, exact permutation p = 0.22; 0.69 would be needed), and
   unrelated to the FPR on posts with identity terms (-0.08;
   `rq2_rq4_relation.csv`). Resampling posts and test rows gives a
   replicate median of about 0.37 with a spread of -0.06 to 0.77
   (`rq2_rq4_bootstrap_relation.csv`). It is not evidence that reliance on
   identity terms and identity-term false positives go together.
4. **Transformer explanations are faithful on the posts they flag but unstable across
   post samples.** Deleting each post's top-SHAP words lowers p(extremist)
   more than deleting random words, for every technique
   (`rq2_faithfulness.csv`), so the attributions find words the models use.
   For the transformers the effect is concentrated in flagged posts: the
   median paired difference is at most 0.011 for 07 and 11 and at most
   0.061 for 12. Across samples, on the same 200
   posts, the test and validation rank agreement of word attributions is
   0.33 (07), 0.38 (11) and 0.42 (12), against 0.66 to 0.74 for the
   classical models (`rq3_same_post_split_agreement.csv`). Top-50 overlap is
   as low for FastText (0.19) as for the transformers (0.16 to 0.21). Under
   a post-level bootstrap, every difference of 07 or 11 from a classical
   technique in rank agreement has an interval that excludes zero, and the
   three transformers do not separate from one another (descriptive;
   `rq3_bootstrap_split_agreement.csv`,
   `rq2_rq3_bootstrap_paired_differences.csv`). This covers post sampling, not the
   SHAP seed or another split, and lower agreement may also reflect context-
   dependent attributions rather than noisier ones. Per-word claims about
   transformers are fragile, and the paper says so.
5. **Lexicons do not cover the vocabulary.** The "topical" category absorbs
   about 35 to 87 percent of positive mass with the lexicons frozen at WP3
   (HurtLex slurs reach at most 3 percent, and one top-50 list in nine holds
   a framing word), so category-level claims depend on curation choices.
6. **Context matters.** Quotation, reporting and counter-speech use the same
   words as extremist posts, which no word-level method separates.

Avenues for progress, each tied to the item it addresses: a larger test split
(1); multi-annotator labels with agreement (2); counterfactual data
augmentation or identity-term-balanced training (3); explanation stability and
deletion faithfulness as reported metrics (4); hand-annotated top words
instead of lexicons (5); a curated functional test set and probes aimed at
context (6; WP9 and WP10 are first steps and do not test context
directly).

## 5. New work packages

* **WP7. Identity counterfactual test (local).** For every test post that
  contains an identity term, remove the term (primary) or replace it with a
  label-balanced, near-zero-coefficient control panel (sensitivity). Re-score the post with each technique's restored predictor and
  report the probability shift, the number of predictions that flip at the
  locked threshold, and paired tests. This turns RQ4's correlation into an
  intervention. Tool: `tools/identity_counterfactual.py`. Closed
  2026-11-04 and rerun on dataset v2 (2026-12-04): on the 135 non-extremist
  test posts with identity terms, removal lowers p(extremist) for all nine
  techniques and also unflags 32 of 100 (07), 44 of 99 (11) and 49 of 105
  (12) flagged extremist posts (Holm p = 2.4e-7, 3.9e-12 and 1.3e-13);
  substitution reproduces both effects; details in `RESEARCH_PLAN.md`,
  WP7.
* **WP8. Framework entry point and report card (local).** Closed
  2026-11-04: `tools/audit.py` and `docs/FRAMEWORK.md`.
* **WP9. Layer-wise probes on the transformer members (Kaggle GPU).**
  Approved 2026-11-04: the notebook is written locally and run on Kaggle.
  Preregistered and written 2026-11-05
  (`docs/preregistrations/WP9_layer_probes.md`,
  `notebooks/13_TRANSFORMER-LAYER-PROBES.ipynb`). Run 2026-12-03 on dataset
  v2: the label is linearly decodable from layer 0 on, fine-tuning adds to
  it in the upper layers for three of the four checkpoints, identity-term
  presence stays decodable at every depth, and removing the final-layer
  identity direction moves no prediction (`RESEARCH_PLAN.md`, WP9).
* **WP10. Zero-shot LLM comparison with self-explanation.** Approved
  2026-11-04 with an open-weight model on a Kaggle GPU; no dataset text is
  sent to a hosted API. Preregistered in
  `docs/preregistrations/WP10_zero_shot_llm.md`. Run 2026-12-03 on dataset
  v2, outside the comparison: test accuracy 0.774, below all nine trained
  techniques; identity FPR ratio 0.89, the only audited model without the
  identity-term gap; its self-explanations pass the deletion test for the
  posts it calls extremist and not for the others (`RESEARCH_PLAN.md`,
  WP10).
