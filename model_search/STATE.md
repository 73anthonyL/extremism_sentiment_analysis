# State of the model search

Updated 2026-12-03.

**Status: round 4 is open.** Leader: `stack_r4_concat_ft`, 0.8806 out-of-fold
accuracy, 0.9020 on validation (765 posts; the out-of-fold figure on 3,568
posts is the steadier one). Rounds 1 to 3 are closed; each has notes under
`rounds/`. The test split is sealed.

## Round 4, in progress

Scored so far (`python -m msearch status`; notes go in `rounds/round_04.md`,
not yet written):

* A neural net in place of logistic regression made no measurable
  difference, as a stacker (`stack_r3_wide_mlp`) or as the head on frozen
  features (`concat_frozen_mlp`, `concat_wide_mlp` against their `_lr`
  controls).
* One model on the concatenated features of several frozen encoders beats a
  stack of one model per encoder: `concat_wide_lr` (13 encoders) 0.8829
  against `stack_r4_singles` 0.8742.
* `stack_r4_concat_ft` (the five-encoder neural net, four fine-tunes, the
  TF-IDF SVM) took the lead. `concat_wide_lr` and `stack_r4_wide_ft` are 0.2
  points above it out-of-fold and were screened out at 73 to 74% (the line
  is 75%): a candidate needs about half a point to pass.

Still to come, in this order:

**A. Second feature batch, on a Kaggle CPU kernel** (`esa-ms-features-r4b`,
14 checkpoints, pushed 2026-12-03 18:59 UTC):

```bash
python kaggle_job.py features-status r4b
python kaggle_job.py features-fetch r4b      # keeps a cache only if it covers every post
python -m msearch run feat_e5_large_lr feat_bge_large_lr feat_allroberta_large_lr feat_bertweet_base_lr \
    feat_twroberta_sentiment_lr feat_twroberta_emotion_lr feat_twroberta_irony_lr feat_twroberta_base_hate_lr \
    feat_goemotions_lr feat_roberta_toxicity_lr feat_dehatebert_lr feat_politics_lr feat_polibertweet_lr \
    feat_deberta_zeroshot_lr
python -m msearch run concat_xl_lr           # 27 feature sets through components/feature_bank.py; about 1 GB
python -m msearch fit-members stack_r4_xl_ft && python -m msearch run stack_r4_xl_ft
```

If `features-fetch` reports a checkpoint as FAILED or REFUSED, do not run its
candidate (with no cache it would load the encoder on the Mac) and take only
that set out of `concat_xl_lr`'s `SPECS`. Never drop a set for its score.
Tell the other session before `concat_xl_lr`.

**B. Fine-tunes with trainer version 2** (`components/transformer_train_v2.py`:
the fold models predict validation and test, a five-epoch schedule). One GPU
job at a time: `ft_dynabench_hate` (pushed 19:31 UTC, started after about an
hour in Kaggle's queue), then `ft_bertweet_base_v2`, `ft_bertweet_large`,
`ft_twroberta_large_hate`, `ft_deberta_v3_large`.

```bash
python kaggle_job.py status <candidate>
python kaggle_job.py fetch <candidate>       # download, ingest, screen, decide; a failed fetch prints REFUSED
python kaggle_job.py push <next candidate>
```

About 3 to 4 GPU hours in all. The first job is the first GPU run of
trainer version 2: read its run log (best epochs, development losses) before
trusting the rest.

**C. Stacks** that add the version-2 fine-tunes and the 27-encoder model to
the leader's members; `rounds/round_04.md`; `python -m msearch close-round`;
`python tools/scan_text_leakage.py`; commit.

Commands that change the loop's state take a file lock
(`external/model_search/.lock`), so a fetch and a local run cannot interleave.

## Rules learned the hard way

* The Mac has 8 GB and is shared with another session. No encoder is loaded
  here without telling that session first, and not at all until the author
  says the machine is free (the system stopped both sessions' jobs for low
  memory on 2026-12-03). Stacks, TF-IDF models and logistic regression on
  cached features are fine.
* A stack refuses to fit a member that has no validation and test
  predictions (`python -m msearch fit-members <stack>` does it on request),
  because that fit can load an encoder.
* torch 2.2 here refuses pickle-format weights, so most tweet and
  hate-speech checkpoints cannot be loaded on the Mac at all. On Kaggle
  (torch 2.11) they load.
* A fine-tune has one cross-fit (the folds of repeat 0), so it and any stack
  containing it have one repeat.

## Later rounds, if round 4 moves the leader

More seeds per fine-tune; re-initialised top layers and R-Drop (both are in
the trainer, untried); large encoders started from hate-speech checkpoints;
a stack whose meta-learner sees the frozen features directly. The loop stops
after three rounds in a row without a new leader, or at round 12.

## Fine-tunes on Kaggle

```bash
python kaggle_job.py upload-data        # once per dataset version: private dataset esa-model-search-data
python kaggle_job.py push <candidate>   # private script kernel esa-ms-<candidate>, GPU T4
python kaggle_job.py status <candidate>
python kaggle_job.py fetch <candidate>  # download, ingest, screen, decide
```

* A fine-tune of a base encoder takes hours on this Mac (8 GB, shared), so
  they go to Kaggle. `python -m msearch train-local <candidate>` exists for
  small models.
* **GPU allowance: 30 hours a week**, shared with the paper's notebook
  reruns (28 hours left on 2026-12-03 10:33 UTC, refresh 2026-12-05 00:00
  UTC). Read it as a duration, `resp.gpu_quota.total_time_allowed.total_seconds()`:
  the printed JSON drops the day part and shows 21600 s, which was misread
  as 6 hours on 2026-12-03 and put the loop's GPU jobs on hold for an hour.
* Kaggle allows two GPU sessions at a time, and a queued kernel holds one.
  The paper's notebooks use one session; the loop uses the other, one job at
  a time. CPU kernels do not count against the allowance.
* The training file is uploaded: private dataset `esa-model-search-data`
  (dataset v2, split v2, the loop's folds).
* The training file holds dataset text and training labels only. Validation
  and test labels stay on this machine.
* `python kaggle_job.py selftest push --cpu [--trainer transformer_train_v2]`,
  then `selftest fetch`, runs the whole path on synthetic text. Trainer
  version 1 passed on a CPU kernel and then ran four real GPU jobs on
  2026-12-03 (torch 2.11.0, transformers 5.20.2), mixed precision included.
* A base-size fine-tune (five folds, two seeds) takes 16 to 21 minutes on a
  T4.

## Smoke test, for the record

On the committed split v1 the whole path was exercised under
`external/model_search_smoke/` (not results): five classical candidates, one
promotion, the refusals, round closing, and the unseal.
