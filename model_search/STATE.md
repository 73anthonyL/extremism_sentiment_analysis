# State of the model search

Updated 2026-12-03.

**Status: round 3 is open and paused.** Leader: `stack_r2_svm_e5`, 0.8519
out-of-fold accuracy, 0.8693 on validation (`rounds/round_02.md`).

Round 3 so far: `feat_dynabench_hate_lr` is scored (0.8552 out-of-fold,
screened out at 71% against the 75% line). The run was then stopped by the
system for low memory on 2026-12-03, during `feat_hatebert_lr`; nothing was
left half-written. Still to run in round 3, one at a time to keep memory
down, and only when the author says the machine is free:

```bash
python -m msearch run feat_hatebert_lr
python -m msearch run feat_toxicbert_lr
python -m msearch run feat_twroberta_large_hate_lr   # the largest: a 355M-parameter encoder
```

Then stacks that add the frozen-feature members to `tfidf_wordchar_svm` and
`emb_e5_base_lr`, the round notes, and `close-round`.

Checkpoints must publish safetensors weights: this environment (torch 2.2)
refuses pickle-format weights. Twitter-RoBERTa-base and BERTweet-base are
pickle-only, so they can be fine-tuned on Kaggle but not here.

To continue: run the next row of the queue below with
`python -m msearch run ...`, analyse the leader or the most interesting
candidate with `python -m msearch analyze`, write `rounds/round_NN.md`, then
`python -m msearch close-round` and commit.

## Queue after round 1

From the literature survey in `rounds/survey.md`, in order of expected gain
per unit of compute. The candidate files exist; none is scored.

| Round | Candidates | Where | State |
|---|---|---|---|
| 1 | Classical TF-IDF models and their stack | Mac | Done |
| 2 | Five frozen sentence-embedding encoders; stacks with TF-IDF | Mac | Done |
| 3 | `feat_twroberta_lr`, `feat_twroberta_hate_lr`, `feat_dynabench_hate_lr`, `feat_hatexplain_lr` (frozen features from tweet- and hate-pretrained checkpoints), then stacks that add them | Mac | Next |
| 4 | One fine-tune on the Mac if a timing run says it fits overnight; otherwise more frozen encoders (large sizes) | Mac | |
| 3-4 | `ft_twitter_roberta`, `ft_bertweet_base`, `ft_roberta_base`, `ft_twitter_roberta_hate`, one at a time; then re-initialised top layers, R-Drop, large encoders | Kaggle GPU | Queued |

Rounds after 1 are a plan, not a commitment: each round's notes say what the
previous results suggest and the queue changes with them.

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
* `python kaggle_job.py selftest push --cpu`, then `selftest fetch`, runs the
  whole path on synthetic text. It passed on 2026-12-03 on a CPU kernel
  (torch 2.11.0, transformers 5.20.2): upload, run, download and the data
  fingerprint all agree. The mixed-precision GPU path has not run on Kaggle
  yet, so watch the first real job.

## Smoke test, for the record

On the committed split v1 the whole path was exercised under
`external/model_search_smoke/` (not results): five classical candidates, one
promotion, the refusals, round closing, and the unseal.
