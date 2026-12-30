# State of the model search

Updated 2026-12-30.

**Status: closed.** Four rounds, 58 candidates. Final leader:
`stack_r4_large_ft`, 0.8913 out-of-fold accuracy, 0.9111 on validation,
0.9020 on test. The test split was opened once, after the search stopped. The
leader does not beat technique 11 (0.9072, McNemar p = 0.60). See
`rounds/round_04.md`. Nothing is queued.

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
