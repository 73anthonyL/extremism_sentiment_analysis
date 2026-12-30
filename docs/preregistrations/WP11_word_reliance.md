# WP11 preregistration: does the word-reliance account hold on the test split?

Committed 2026-12-30, before any quantity below was computed on a test post
and before the two new training jobs (section 5) were started. If a rule has
to change afterwards, the change is an amendment at the end of this file and
is stated with the results.

## 1. Where the hypotheses come from

Exploratory work on 2026-12-23 (kept under `external/`, never committed) read
errors on the 3,568 training posts, scored out of fold, and retrained twenty
model variants with near-copies held out together. It suggested three
conclusions. This file fixes the tests that decide whether the paper may
state them.

* **K1. Words decide.** Whatever the model or the features, a short list of
  words carries most of the decision.
* **K2. The words count the same whatever is said with them.** A strong word
  keeps most of its credit when the post is harmless. That predicts where the
  errors are: harmless posts that contain a strong word, and extremist posts
  that contain none.
* **K3. What is missing is the claim, not more of the same.** More posts,
  larger encoders and training tricks aimed at the words leave the errors in
  place; stating who is targeted, what is claimed and whether the author
  endorses it adds information the classifiers lack.

## 2. What is not blind

* RQ4 already showed on this test split that false positives concentrate on
  posts that name a group, and 20 or so of the 31 strong words are identity
  terms. T1 is therefore partly expected. T2, T3, T4 and Q are new.
* The word tables of the test runs (RQ2) had been read. The strong-word list
  uses training posts only (`WP11_strong_words.txt`).
* Validation errors were read on 2026-12-23. Validation is a replication, not
  a fresh check.

## 3. Tests on the nine frozen techniques

Inputs: the committed test probabilities at the locked thresholds, and the
per-post values of the committed whole-model test SHAP runs (765 posts for 01
to 06, 200 for 07, 11 and 12). Nothing is refitted. A post "has a strong
word" if any of its `\w+` tokens is in the list.

| | Quantity, per technique | Test | Supports the account if |
|---|---|---|---|
| T1 | False-positive rate on non-extremist posts with a strong word minus without | Fisher exact, Holm over nine | positive and Holm p < 0.05 |
| T2 | Miss rate on extremist posts without a strong word minus with | Fisher exact, Holm over nine | positive and Holm p < 0.05 |
| T3 | Credit ratio: mean SHAP credit of a strong word in non-extremist posts over its mean in extremist posts, same words, weighted by the smaller count | 95% interval, 2,000 draws over near-copy families | lower bound above 0.5 |

T3 on the linear techniques is close to a check of the measure: a linear
model gives a word the same weight everywhere, so a ratio near 1 is expected
by construction. The informative rows are 07, 11 and 12.

**T4, word-list classifier.** Logistic regression (C = 1) on the presence of
the 31 words and nothing else, fitted on the training split, threshold chosen
on validation by accuracy on the kit's grid, scored once on test. Reported
beside the nine techniques with accuracy, F1, ROC-AUC. It has no attribution
artifact, so it takes no part in RQ2 to RQ4. Prediction: ROC-AUC at least
0.80. No test; descriptive.

**Reading.** K1 and K2 are stated for "all nine techniques" only if every
technique meets the criterion, and otherwise with the count that does.

## 4. How much near-copies carry (descriptive, no hypothesis test)

A test post has a near-copy if its word set overlaps a training post's by
Jaccard 0.7 or more (92 of 765 posts, counted before any score was read). For
the nine techniques: accuracy, F1 and recall on all test posts, on posts
without a near-copy, and on posts with one, with intervals over near-copy
families. The locked thresholds are unchanged.

For technique 11 only: test posts that also occur in the public Dynabench
hate-speech data (word overlap 0.8 or more, posts of five words or more),
because one of its members was fine-tuned on Dynabench. Accuracy of 07, 11
and 12 with those posts removed.

## 5. New runs (Kaggle GPU, one session)

Data, folds, families and recipe are those of the 2026-12-23 runs: the 3,568
training posts in five folds with near-copy families (word overlap 0.5) kept
together, RoBERTa-base, seed 30. No test post is loaded except in Q.

**Q. Do the four questions add information on test posts?**
`Qwen/Qwen3-4B-Instruct-2507` answers the same four forced-choice questions
as before (target, stance, claim, wording; both option orders; same prompt)
for the 765 test posts. Logistic regression (standardised, C = 1) on
technique 12's logit plus the sixteen answer log-odds is fitted on the
training posts, using out-of-fold RoBERTa scores; its threshold and that of
the comparison are chosen on validation by accuracy; both are scored once on
test. Comparison: technique 12 as committed. *Primary:* F1 difference, 95%
paired bootstrap over near-copy families (2,000 draws). *Supports K3 if* the
interval lies above zero. With 206 extremist posts an effect of the size seen
in training (+0.035) may not be resolved; an interval that includes zero is
reported as "not confirmed at this sample size". Secondary, descriptive:
ROC-AUC difference, McNemar on the decisions, false-positive rate on posts
with a strong word. The combination has no SHAP run, so it takes no part in
RQ2 to RQ4.

**R1. Does training on reward instead of likelihood make the classifier read
context?** Two epochs of the usual recipe, then a third epoch in one of three
arms: cross-entropy (control); REINFORCE with reward 1 for a right decision
and 0 for a wrong one; REINFORCE with an extra penalty of 1 for the two errors
K2 predicts (flagging a harmless post with a strong word, missing an extremist
post without one; words chosen inside the fold). The policy's own expected
reward is the baseline. *Primary:* ROC-AUC among held-out posts that contain a
strong word, reward arm minus control, interval over families. *Helps if* the
interval is above zero. Prediction: neither arm helps, because with one
decision per post and a known label the reward is a reweighting of the
likelihood and brings no new information.

**R2. How few words does the decision need?** A reader (RoBERTa-base) is
trained on posts with random subsets of their words, so it can score any
subset. A policy (a second RoBERTa-base with one score per word) is trained by
REINFORCE to pick k words that make the frozen reader right, with its greedy
choice as the baseline. On held-out posts the reader scores the k words picked
by (a) the policy, (b) SHAP on the ordinary classifier, largest absolute
values, (c) fixed word weights from a TF-IDF logistic regression, which know
nothing of the post, (d) chance; k = 1, 2, 3, 5 and the whole post. *Supports
K1 if* three words by (b) or (c) reach a ROC-AUC within 0.03 of the whole
post. (a) is an upper reference: the policy reads the whole post and can pass
on what it understood through its choice.

## 6. How good can a classifier of this dataset get?

The model search (`model_search/`, a side track with its own protocol) is
closed after round 4 whatever that round shows: the authors asked for few
iterations. Then its leaders are scored on test once, as its protocol says.
"The committed ensemble is as good as we could get" is supported if (i) the
final leader does not beat technique 11 on test (McNemar p >= 0.05) and (ii)
the gain per round is shrinking. Neither proves that no better classifier
exists, and the paper will not say so.

## 7. Limits stated in advance

SHAP and the deletion measures say what a model uses, not why a post is
extremist. The questions are answered by another model and were written after
reading training errors, and they follow the labelling rules, which also
shaped the labels. One dataset, post-level labels, text only.

## Amendment 1, 2026-12-30, after T1 to T4 were read

*What was seen.* T1 and T2 met their criterion for nine of nine techniques. T3
met it for the six classical techniques. For 07, 11 and 12 it did not: ratio
0.72 [0.41, 1.17], 0.42 [0.22, 0.75] and 0.73 [0.46, 1.13]. Their committed
runs explain 200 of the 765 test posts, 97 uses of a strong word in all. T4's
prediction failed: ROC-AUC 0.74, not 0.80.

*What is added.* The same explainer (`nk.explain`, 500 evaluations, seed 30)
on every test post that contains a strong word (262 posts: 123 non-extremist,
139 extremist), for 07, 11 and 12, with their restored frozen predictors. A
post without a strong word contributes nothing to the ratio, so this is the
ratio on the whole test split. The criterion stays as it was: lower bound
above 0.5, 2,000 draws over the families of all 765 test posts. There are no
further posts to add, so there is no second extension.

*How it is read.* These rows replace the 200-post rows as the T3 result for
07, 11 and 12, and both are reported. If a technique still misses the bar, K2
is not claimed for it. For 11 the 200-post estimate is itself below 0.5, so
the likely reading is that the ensemble discounts a strong word in harmless
posts more than any single model does, and the paper will say that.

*Checks.* Each restored predictor must reproduce its committed test
probabilities within 0.01. On the posts both runs explain, the new and the
committed values of the strong words must correlate above 0.95.

## Results, 2026-12-30

T3 for 07, 11 and 12 uses the runs of amendment 1, on all 262 test posts with a
strong word.

| | Criterion | Result | Met |
|---|---|---|---|
| T1 | false positives concentrate on posts with a strong word | nine of nine | yes |
| T2 | misses concentrate on posts without one | nine of nine | yes |
| T3 | lower bound of the credit ratio above 0.5 | eight of nine; not 11 | **not for 11** |
| T4 | the 31 words alone reach ROC-AUC 0.80 | 0.739 | **no** |
| Q | questions raise technique 12's F1 on test | -0.001 [-0.030, 0.029] | **no** |
| R1 | prediction: neither reward arm helps | -0.006 [-0.025, 0.011] and -0.023 [-0.045, 0.004] on posts with a strong word | prediction held |
| R2 | three words within 0.03 ROC-AUC of the whole post | SHAP -0.053 [-0.064, -0.042], fixed weights -0.049 [-0.062, -0.037] | **no** |
| 6 | the search's final leader does not beat technique 11, and the gain per round shrinks | 0.902 against 0.907, McNemar p = 0.60; gains of 1.8, 2.4 and 1.5 points, then 0.08 from the last member added | (i) yes; (ii) only from the second round on |

*What this does to the three conclusions.*

* **K1** cannot be stated as "a short list of words decides". Both tests of
  how far words alone go missed their bar. What the tests support is weaker:
  the errors of every technique follow the words (T1, T2), and a few words go
  most of the way (whole post 0.887; three words 0.834 to 0.839; five words
  chosen by SHAP 0.860; three words chosen by chance 0.733). Fixed word
  weights that know nothing of the post do as well as SHAP values computed on
  the post at three words.
* **K3** loses its positive half. That the missing information is the claim
  was to be shown by Q, and Q did not show it. The secondary measures point
  both ways: ROC-AUC rises by 0.011 [0.001, 0.022], and the false-positive
  rate on harmless posts with a strong word rises too, from 23.6% to 30.9%.
  The gain of 0.035 in F1 seen on training posts did not repeat. Of its
  negative half, "training tricks leave the errors in place" stands for reward
  training (R1). "Larger encoders leave them in place" does not: at equal
  recall the search's better candidates raise far fewer false alarms on
  harmless posts with a strong word (33.7% down to 12.1%, exploratory,
  `model_search/rounds/round_04.md`). What stays is the misses on extremist
  posts without one.

* **K2** (T3, amendment 1). A strong word keeps 0.68 [0.55, 0.91] of its
  credit in harmless posts for 07, 0.75 [0.62, 0.97] for 12 and 0.47
  [0.36, 0.68] for 11. The first two meet the bar and 11 does not, so K2 is
  not claimed for the ensemble. All three intervals end below 1: the
  transformers do discount the word in harmless posts, and the most accurate
  technique discounts it most. On the 200-post runs 07 and 12 had missed the
  bar too. Checks: each restored predictor reproduced its committed test
  probabilities within 0.007, and the values shared with the committed runs
  correlate at 1.00. The post hoc check below limits how K2 may be read.

*Limits of R1.* Two reward arms were compared with one control without a
correction for two tests, and each arm was trained once per fold, so the
intervals leave out training noise. Plain reward was worse than the control
on all posts (-0.016 [-0.030, -0.006]).

## Post hoc check, 2026-12-30: is the reliance too strong?

Not preregistered. Thought of after T1 and T2 were read, because they have a
simpler explanation than K2: 53.1% of test posts with a strong word are
extremist, against 13.3% of those without. Any imperfect model that knows
this will put its false alarms on the first group and its misses on the
second. T1 and T2 therefore show where the errors are, not that the words are
given too much weight.

`word_reliance.py justified` asks the second question: at equal model score,
does a strong word still say anything about the label
(`rq4_strong_word_justified.csv`)? A negative term means too much weight.

| | Term for a strong word at equal score | Reading |
|---|---|---|
| 01 to 06 | +0.77 to +1.26, every interval above 0 | too little weight |
| 07 | +0.41 [-0.21, 0.96] | no evidence of either |
| 11 | -0.12 [-0.96, 0.54] | no evidence of either |
| 12 | +0.20 [-0.36, 0.73] | no evidence of either |

We found no sign that any technique gives strong words more weight than these
labels justify. For the three transformers that is weak evidence: their
intervals are wide, and 11's reaches -0.96, so a moderate excess is not ruled
out. (Corrected 2026-12-30: this said that no technique gives them too much
weight, and three interval ends under K2 were off by 0.01.) Within the posts that have a
strong word, ROC-AUC runs from 0.85 to 0.94, so the techniques also read more
than the word. **K2 is not to be written as over-reliance.** On this dataset
the words are good evidence, which is a likely reason why taking them away or
rewarding the model for ignoring them has not helped. The check is only about
posts drawn like ours. On HateCheck, whose sentences pair the same words with
harmless meanings on purpose, no trained variant got more than 22% of
positive statements about groups right (exploratory, 2026-12-23).

The same holds for the frozen identity lexicon, and so for the gap RQ4
reports: 47.5% of test posts with an identity term are extremist, against
16.5% of those without. The term is +0.81 to +1.32 for 01 to 06 (every
interval above 0), +0.37 [-0.18, 0.97] for 07, -0.13 [-0.83, 0.53] for 11 and
+0.13 [-0.37, 0.67] for 12.
