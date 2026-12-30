# Round 4: many frozen encoders, large fine-tunes, and the last stacks

2026-12-03 to 2026-12-30. The last round: the authors asked for few
iterations, so the search ends here whatever the round shows
(`docs/preregistrations/WP11_word_reliance.md`, section 6).

## How the round ends (written 2026-12-30, before any DeBERTa-v3-large score existed)

`stack_r4_large_ft` was written as the last stack. It took the lead by a
point, so stopping there would leave open whether one more large encoder does
the same. DeBERTa-v3-large was planned for this round and its first job
failed for a software reason (its weights load in half precision under
transformers 5, which mixed-precision training refuses). It runs once more.
If it finishes, one stack adds it to the leader's nine members and nothing
else changes. Then the round closes, the search stops, and the last leader is
scored on test once. If the job fails again, the search stops with the leader
it has.

## What happened

| Candidate | OOF accuracy | OOF ROC-AUC | Outcome |
|---|---|---|---|
| Single frozen encoders (`feat_*_lr`, 22 of them) | 0.7738 to 0.8508 | 0.773 to 0.903 | Screened out, all of them |
| `concat_frozen_lr`, five encoders side by side | 0.8748 | 0.922 | Screened out |
| `concat_wide_lr`, thirteen encoders | 0.8829 | 0.934 | Screened out (73%, line 75%) |
| `concat_xl_lr`, twenty-seven encoders | 0.8830 | 0.935 | Screened out (74.6%) |
| `concat_frozen_mlp`, `concat_wide_mlp` (neural nets) | 0.8774, 0.8805 | 0.929, 0.930 | Screened out |
| `ft_bertweet_large` | 0.8686 | 0.914 | Screened out |
| `ft_dynabench_hate` | 0.8744 | 0.915 | Screened out |
| `ft_twroberta_large_hate` | 0.8753 | 0.925 | Screened out (14%); the highest single fine-tune |
| `stack_r4_concat_ft` | 0.8806 | 0.937 | Led (90% against `stack_r3_wide`) |
| `stack_r3_wide_mlp`, `stack_r4_singles`, `stack_r4_xl_ft`, `stack_r4_wide_ft` | 0.8742 to 0.8828 | 0.931 to 0.939 | Screened out |
| `stack_r4_large_ft`, nine members | 0.8913 | 0.945 | **Leader** (100%, then 100%); 0.9111 on validation |

## What it shows

* **Going from thirteen to twenty-seven encoders adds nothing** (0.8829,
  0.8830). A neural net in place of logistic regression adds nothing either.
* **Large fine-tunes add about a point to a stack, not on their own.** The
  gain per round was 1.8, 2.4 and 1.5 points: smaller in the last round, but
  not yet flat. The search does not show that a ceiling has been reached.
* **Better candidates clear harmless posts, and keep missing the same
  extremist ones** (`python error_places.py`, `results/error_places.csv`).
  Compared where each candidate catches 70% of the extremist posts, from the
  TF-IDF logistic regression to the leader: false alarms on harmless posts
  with a strong word fall from 33.7% to 12.1%, and on those without one from
  8.9% to 1.9%. The miss rate on extremist posts without a strong word stays
  where it was, 44.9% and 44.0%, against 21.8% and 22.4% on those with one.
  Over the 55 candidates above 80% accuracy the rank correlation with
  accuracy is -0.95 for both false-alarm rates and -0.26 for the misses.
  Exploratory: the words were chosen on these posts, and the candidates share
  members, so they are not 55 independent models.

**Correction, 2026-12-30.** The first version of these notes said that
accuracy does not lower false alarms on strong words (rank correlation
+0.17). That compared each candidate at its own threshold. The more accurate
ones use theirs to catch more extremist posts, which hides the gain. At equal
recall the false alarms fall.
