# State of the model search

Updated 2026-12-03.

**Status: round 4 is open.** Leader: `stack_r3_wide`, 0.8761 out-of-fold
accuracy, 0.8837 on validation (`rounds/round_03.md`). Rounds 1 to 3 are
closed; each has notes under `rounds/`.

## Round 4, in progress

Two themes, from what carried the round-3 stack (checkpoints that others
trained on hate speech).

**A. Frozen features from eight hate-speech and toxicity checkpoints,
computed on Kaggle** (a CPU kernel: no GPU session, no allowance, and no
encoder loaded on the Mac).

```bash
python kaggle_job.py features-push r4a feat_hatebert_lr feat_toxicbert_lr feat_twroberta_large_hate_lr \
    feat_toxigen_roberta_lr feat_unbiased_toxic_roberta_lr feat_twroberta_hate_multiclass_lr \
    feat_hatexplain_lr feat_twroberta_offensive_lr        # pushed 2026-12-03 17:16 UTC
python kaggle_job.py features-status r4a
python kaggle_job.py features-fetch r4a      # keeps a cache only if it covers every post
python -m msearch run feat_hatebert_lr ...   # then score each: logistic regression only, no encoder
```

If `features-fetch` reports a checkpoint as failed or refused, do not run its
candidate: with no cache it would load the encoder on the Mac.

**B. Fine-tunes with trainer version 2** (`components/transformer_train_v2.py`:
the fold models predict validation and test, a five-epoch schedule). One GPU
job at a time, shortest first:

```bash
python kaggle_job.py push ft_dynabench_hate        # then status, then fetch
python kaggle_job.py push ft_bertweet_base_v2      # the recipe check: same encoder as ft_bertweet_base
python kaggle_job.py push ft_bertweet_large
python kaggle_job.py push ft_twroberta_large_hate
python kaggle_job.py push ft_deberta_v3_large
```

About 3 to 4 GPU hours in all. Agreed with the paper-rerun session on
2026-12-03: its notebooks go first; the loop's batch starts when its kernel
`esa-v2-14` finishes, then one session each.

**C. Stacks** over the round-3 members plus whatever A and B add; the round
notes (`rounds/round_04.md`); `python -m msearch close-round`; commit.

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
