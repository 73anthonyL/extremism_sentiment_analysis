# Model search

A side track, kept apart from the paper: a loop that proposes classifiers for
the study dataset, scores them, and keeps the one that is ahead. It exists to
see how accurate a classifier of this dataset can get. Nothing here feeds the
paper's tables, `results_summary/`, `research_loop/` or the RQ outputs, and a
model from here enters the paper only if it is later written up as a numbered
notebook with both artifacts.

## What is where

| Path | What it holds |
|---|---|
| `msearch/` | The harness: data and folds (`data.py`), metrics and comparisons (`evaluate.py`), the stages and the promotion rule (`loop.py`), storage and guards (`store.py`), leaderboard and error breakdown (`report.py`). |
| `candidates/<name>.py` | One model definition each. Frozen once scored. |
| `components/` | Code shared by candidates. A candidate's frozen hash covers the components it imports. |
| `results/` | Committed, text-free: one JSON per candidate, the loop state, the test-access log. |
| `rounds/round_NN.md` | Each round's reasoning: what was tried, why, what happened, what follows. |
| `LEADERBOARD.md` | Generated from `results/`. |
| `STATE.md` | Where the loop stands and what to do next. Read this first when resuming. |
| `../external/model_search/` | Not committed: per-post predictions, sealed test predictions, error listings with text, embedding cache. |

## Protocol

The data is dataset v2 with split v2 (3,568 train / 765 validation / 765
test), read through `tools/split_protocol.py`. The loop pins the file hashes
on first use and refuses to continue if they change.

1. **Cross-validation.** Each candidate is scored by repeated 5-fold
   cross-validation on the training split. Folds are stratified and keep
   near-duplicate posts together (`data.near_duplicate_groups`), and are the
   same for every candidate. Any tuning a candidate does happens inside each
   fit. The decision threshold is the accuracy-maximising one on its
   out-of-fold probabilities. The out-of-fold (OOF) score is the mean over
   repeats, so it estimates one fitted model, not an average of several.
2. **Screening.** The candidate is compared with the current leader on the
   same OOF posts by a paired bootstrap over near-duplicate groups. It passes
   if it is ahead in at least 75% of draws.
3. **Confirmation.** A candidate that passes is fitted once on the whole
   training split and its validation metrics are computed, once. It becomes
   the leader if it is ahead of the leader on the OOF and validation posts
   taken together (4,333 posts) in at least 90% of draws.
4. **Rounds.** A round is one batch of candidates with a written reason. The
   loop stops after 3 rounds in a row without a new leader, or after 12.
5. **Test.** Test predictions are stored sealed. After the loop has stopped,
   every model that ever led is scored on the test split once, with a McNemar
   test between consecutive leaders. Test never decides anything.

A stacked candidate is fitted on its members' OOF predictions without
re-nesting them, so its own OOF score is mildly optimistic.

Accuracy is the deciding metric. Every result also records balanced accuracy,
macro-F1, extremist-class precision, recall and F1, ROC-AUC, PR-AUC, Brier
score, calibration error, and the false-positive rate on non-extremist posts
with and without an identity term.

## Commands

From this folder, with the repository's `.venv`:

```bash
python -m msearch status
python -m msearch run <candidate> [<candidate> ...]   # cross-validate, screen, decide
python -m msearch analyze <candidate> --against <other>
python -m msearch close-round
python -m msearch unseal                              # only after the loop has stopped
python -m pytest tests -q
```

`--smoke` before the command runs on whatever split the checkout has and
keeps everything under `external/model_search_smoke/`: for checking the code.
