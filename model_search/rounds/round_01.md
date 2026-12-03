# Round 1: classical baselines

2026-12-03. Dataset v2, split v2 (merged from `631d0b0d`).

## Why these

The loop needs a leader before anything can be said to beat it. The
repository's own classical techniques (notebooks 01 to 05) are the natural
start, re-scored here under the loop's protocol so later candidates are
compared on the same folds. NB-SVM and a stack of the four were added because
they cost seconds.

## What happened

Always answering "non-extremist" scores 0.7335 on the training split.

| Candidate | OOF accuracy | OOF macro-F1 | OOF extremist recall | OOF ROC-AUC | Validation accuracy | Outcome |
|---|---|---|---|---|---|---|
| `tfidf_word_lr` | 0.8240 | 0.7467 | 0.5096 | 0.8704 | 0.8366 | First leader |
| `tfidf_wordchar_lr` | 0.8307 | 0.7712 | 0.6015 | 0.8702 | 0.8314 | Led (ahead in 97% of draws out-of-fold, 92% with validation) |
| `tfidf_wordchar_svm` | 0.8335 | 0.7697 | 0.5759 | 0.8753 | 0.8405 | **Leader** (92%, then 96%) |
| `nbsvm_word` | 0.8255 | 0.7483 | 0.5096 | 0.8466 | not scored | Screened out (2%) |
| `stack_classical` | 0.8326 | 0.7746 | 0.6102 | 0.8745 | not scored | Screened out (31%) |

The three promotions are small steps: 0.7 points, then 0.3. Adding character
n-grams to word n-grams is the one change that clearly helped.

## What the leader gets wrong

From its out-of-fold predictions on the 3,568 training posts
(`python -m msearch analyze tfidf_wordchar_svm --against tfidf_word_lr`):

* **It misses extremist posts far more than it raises false alarms.** Recall
  on the extremist class is 0.58: of 591 posts it gets wrong in most repeats,
  402 are missed extremist posts and 189 are false alarms.
* **The posts added in v2 are harder.** It misses 63% of the extremist posts
  among the rows added in v2 against 32% among the original rows; overall
  accuracy is 0.811 against 0.850.
* **Long posts are harder.** It misses 61% of extremist posts of 26 words or
  more, against 32% of those of 10 words or fewer.
* **Identity terms triple the false-alarm rate.** 14.6% of non-extremist
  posts that contain an identity term are flagged, against 4.7% of those
  that do not. Accuracy is 0.736 on posts with an identity term and 0.884
  on the rest.
* **The classical models fail on the same posts.** Its errors correlate 0.87
  with the word-only logistic regression's: 505 posts both get wrong, 86 only
  it does, 116 only the other. That is why stacking them gained nothing.

Reading the most confident mistakes (the listing with text stays under
`external/`): the missed extremist posts are mostly ones whose extremism is in
what is wished or asserted rather than in the vocabulary (threats and abuse in
everyday words, denial or contempt stated politely), plus a number whose label
looks debatable. The false alarms are mostly neutral statements about, or
defences of, a named group, where the group's name and words like "genocide"
or "terrorist" appear but the stance is the opposite.

## What follows

Both error types need the model to read stance and meaning, not vocabulary,
and a model with different errors is what a stack needs. Round 2 tries the
cheapest such models: frozen sentence-embedding encoders into logistic
regression, alone and stacked with the leader. Round 3 fine-tunes encoders on
the Kaggle GPU.
