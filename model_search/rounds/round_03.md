# Round 3: fine-tuned encoders, one hate-speech checkpoint, and a stack of all kinds

2026-12-03.

## Why these

Round 2's leader, a stack of a TF-IDF SVM and a frozen sentence encoder,
still missed a third of the extremist posts. The survey's next steps were
encoders that have read tweets or hate speech before: used frozen, as round 2
used sentence encoders, and fine-tuned on the Kaggle GPU.

## What happened

| Candidate | OOF accuracy | OOF macro-F1 | OOF extremist recall | OOF ROC-AUC | Validation accuracy | Outcome |
|---|---|---|---|---|---|---|
| `feat_dynabench_hate_lr` | 0.8552 | 0.8058 | 0.6586 | 0.8869 | not scored | Screened out (71%, under the 75% line) |
| `ft_twitter_roberta` | 0.8537 | 0.8062 | 0.6730 | 0.9080 | not scored | Screened out (66%) |
| `ft_bertweet_base` | 0.8629 | 0.8209 | 0.7098 | 0.9168 | 0.8536 | Led (99% out-of-fold, 92% with validation) |
| `ft_roberta_base` | 0.8517 | 0.8044 | 0.6751 | 0.9031 | not scored | Screened out (2% against BERTweet) |
| `ft_twitter_roberta_hate` | 0.8615 | 0.8220 | 0.7319 | 0.9111 | not scored | Screened out (38% against BERTweet) |
| `stack_r3_bertweet_svm_e5` | 0.8610 | 0.8170 | 0.6951 | 0.9186 | not scored | Screened out (26%) |
| `stack_r3_wide` | 0.8761 | 0.8358 | 0.7140 | 0.9322 | 0.8837 | **Leader** (100%, then 100%) |

Leader after round 2: `stack_r2_svm_e5`, 0.8519 out-of-fold, 0.8693 on
validation. Leader now: `stack_r3_wide`, 0.8761 and 0.8837. Its interval for
the gain over BERTweet alone, on the out-of-fold and validation posts
together, is +0.8 to +2.4 points.

A fine-tune is cross-fitted once, on the folds of repeat 0, with two seeds
averaged per fold. So the fine-tunes and any stack that contains one have one
repeat, not three, and no spread across repeats.

Three frozen-feature candidates planned for this round did not run: the
system stopped the run for low memory. They move to round 4, computed on
Kaggle.

## What it shows

* **Fine-tuning a base-size encoder beats freezing one by one to two points,
  and what the encoder was pretrained on matters as much as fine-tuning.**
  RoBERTa-base fine-tuned (0.8517) does no better than the round-2 stack of
  frozen models. The tweet-pretrained encoders do: BERTweet 0.8629, and
  Twitter-RoBERTa started from a hate-speech classifier 0.8615. Those two
  cannot be told apart (-0.1 points, interval -1.3 to +1.0).
* **One fine-tune is not a stable classifier at a fixed threshold.**
  BERTweet's validation predictions come from two fits on all training rows,
  and those two fits call 34.5% of validation posts extremist where its fold
  models call 24.9% of training posts extremist. At the threshold chosen
  out-of-fold its validation accuracy (0.8536) is 1.6 points below the
  previous leader's (0.8693; 42 posts only it gets right against 54, p =
  0.26), with recall 0.86 and a false-alarm rate of 36% on posts that name a
  group. It took the lead on the pooled count (interval -0.3 to +1.6 points):
  a marginal promotion, and it held the lead for one step.
* **A stack of unlike models is the real gain.** Adding the TF-IDF SVM and
  the e5 model to BERTweet changes nothing (0.8610). Adding the other three
  fine-tunes and the frozen hate-speech features as well gains 1.3 points
  out-of-fold and 3.0 on validation (47 posts only the stack gets right
  against 24, p = 0.009). It is also the best-calibrated model so far
  (calibration error 0.018) and lifts ROC-AUC from 0.917 to 0.932.
* **The models that have seen hate-speech labels elsewhere carry the stack.**
  Meta-learner weight per standard deviation of a member's logit: frozen
  Dynabench hate features +0.82, the fine-tune started from a hate-speech
  classifier +0.80, BERTweet +0.65, the TF-IDF SVM +0.24, e5 +0.23,
  Twitter-RoBERTa +0.21, RoBERTa -0.15. The frozen hate-speech features'
  errors are the least like anyone else's (correlation 0.37 to 0.45; the
  fine-tunes among themselves 0.54 to 0.76).
* **What is left.** 109 of the 3,568 training posts are wrong for all seven
  members; for the other 97% at least one member is right. The leader still
  misses 44% of extremist posts of 26 words or more and 40% of those among
  the rows added in v2 (23% among the original rows). Its false-alarm rate
  on non-extremist posts that name a group is 17.4% out-of-fold and 21.4% on
  validation, against 2.6% and 3.2% on posts that do not.

## Caveats

* The hate-speech checkpoints bring labels from other datasets. This dataset
  is a public compilation whose posts' sources have not been traced here, so
  it cannot be ruled out that some of its posts were in those checkpoints'
  training data. The split is clean within this dataset; the caveat is about
  what the accuracy would mean on new posts.
* Scoring `stack_r3_wide` made the loop fit a member's missing validation
  features, which loaded an encoder on the Mac without warning. A stack now
  refuses to fit its members unless asked (`python -m msearch fit-members`).

## What follows

Round 4 follows the weights: more checkpoints that others trained on hate
speech and toxicity, as frozen features (computed on a Kaggle CPU kernel, so
no encoder is loaded on the Mac) and as starting points for fine-tuning; the
large versions of the two best encoders; and a trainer change so that
validation and test are predicted by the fold models, averaged, instead of
by one or two fits on all rows (`components/transformer_train_v2.py`). Then
stacks over whatever these add.
