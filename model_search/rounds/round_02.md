# Round 2: frozen sentence embeddings, and stacks that mix them with TF-IDF

2026-12-03.

## Why these

Round 1's leader, a TF-IDF linear SVM, missed 42% of extremist posts and
raised false alarms on neutral posts that name a group; the four classical
models failed on the same posts (error correlation 0.87), so stacking them
gained nothing. This round tries the cheapest models that read meaning rather
than vocabulary: five pretrained sentence encoders, left frozen, each into
logistic regression. If their errors differ from the TF-IDF models', a stack
of the two kinds should beat both.

## What happened

| Candidate | OOF accuracy | OOF macro-F1 | OOF extremist recall | OOF ROC-AUC | Validation accuracy | Outcome |
|---|---|---|---|---|---|---|
| `emb_mpnet_lr` | 0.8379 | 0.7794 | 0.6057 | 0.8944 | 0.8627 | Led (79% out-of-fold, 93% with validation) |
| `emb_bge_small_lr` | 0.8329 | 0.7817 | 0.6544 | 0.8873 | not scored | Screened out (16%) |
| `emb_bge_base_lr` | 0.8412 | 0.7872 | 0.6334 | 0.8922 | not scored | Screened out (74.5%, under the 75% line) |
| `emb_e5_base_lr` | 0.8430 | 0.7819 | 0.5882 | 0.8995 | 0.8706 | Led (88%, then 92%) |
| `emb_gte_base_lr` | 0.8373 | 0.7739 | 0.5776 | 0.8908 | not scored | Screened out (6%) |
| `stack_r2_svm_e5` | 0.8519 | 0.8035 | 0.6667 | 0.9059 | 0.8693 | **Leader** (100%, then 99%) |
| `stack_r2_all` | 0.8551 | 0.8023 | 0.6344 | 0.9106 | 0.8719 | Passed screening (90%), not confirmed (89%, under the 90% line) |

Leader after round 1: `tfidf_wordchar_svm`, 0.8335 out-of-fold, 0.8405 on
validation. Leader now: `stack_r2_svm_e5`, 0.8519 and 0.8693. Its interval
for the gain over the single e5 model, on the out-of-fold and validation
posts together, is +0.1 to +1.3 points.

## What it shows

* **A frozen sentence encoder with a linear head matches or beats TF-IDF
  here.** Four of the five base-size encoders score above the TF-IDF SVM
  out-of-fold, by 0.4 to 1.0 points, and are much better calibrated
  (calibration error 0.015 to 0.02 against 0.045). No encoder was trained.
* **Their errors are different, and that is where the gain is.** The e5
  model's errors correlate 0.62 with the TF-IDF SVM's (185 posts only it
  gets wrong, 231 only the SVM does, 360 both), against 0.87 among the
  classical models. The two-member stack gains 0.9 points over e5 alone.
* **The stack recovers extremist posts.** Recall on the extremist class rises
  from 0.58 (either member alone) to 0.67. Misses among the rows added in v2
  fall from 55% to 47%, and among posts of 26 words or more from 57% to 47%.
* **The price is more false alarms on posts that name a group.** The
  false-alarm rate on non-extremist posts with an identity term is 19.2% for
  the leader, against 14.6% for the TF-IDF SVM and 15.2% for e5 alone; on
  posts without one it is 4.1%. The nine-member stack, which did not take the
  lead, has the lowest such rate of the round (15.8% out-of-fold, 12.4% on
  validation) at slightly higher accuracy.
* **The nine-member stack is ahead of the two-member one but not by enough
  to say so.** +0.3 points, interval -0.2 to +0.8. It stays on the board as
  the stronger number and the weaker claim.

## What follows

Round 3, on the Mac: frozen features from encoders that were pretrained on
tweets or already trained on hate-speech data by others, which may carry the
stance signal the general sentence encoders lack; then stacks that add them.
Fine-tuning is the obvious next step after that, and is held back only by
compute: the Kaggle GPU allowance is committed to the paper this week, so a
fine-tune will be timed on the Mac first.
