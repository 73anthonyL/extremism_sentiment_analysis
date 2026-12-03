# State of the model search

Updated 2026-12-03.

**Status: round 2 closed, round 3 next.** The loop runs on dataset v2 and
split v2 (merged from `631d0b0d`). Leader after round 2: `stack_r2_svm_e5`
(a TF-IDF SVM stacked with a frozen e5 sentence-embedding model), 0.8519
out-of-fold accuracy, 0.8693 on validation. `LEADERBOARD.md` has every
candidate; `rounds/round_02.md` says why it leads and what round 3 tries.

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
| later | `ft_twitter_roberta`, `ft_bertweet_base`, `ft_roberta_base`, `ft_twitter_roberta_hate`; re-initialised top layers, R-Drop; large encoders | Kaggle GPU, on hold | |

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
* **GPU jobs are on hold (2026-12-03).** The account's weekly GPU allowance is
  6 hours (`get_accelerator_quota_statistics`: 21600 s, refresh 2026-12-05
  00:00 UTC), shared with the paper's notebook reruns, which need more than
  what is left. The loop pushes no GPU kernel before the refresh unless the
  author says so, and the paper's notebooks go first after it. Kaggle also
  allows only two GPU sessions at a time, and a queued kernel holds one.
  CPU kernels do not count against the allowance.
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
