# State of the model search

Updated 2026-12-03.

**Status: harness built and tested; no candidate scored yet.** Training waits
for the commit that adopts dataset v2 and split v2 (the author's choice). This
branch (`research/model-search-loop`) was cut from `839db499`, which is still
on split v1, so `python -m msearch run ...` refuses here until that commit is
merged in.

## To start round 1

1. Merge the branch that carries the dataset-v2 commit into this one. Check
   `python -m msearch duplicates` runs (it loads the data and applies every
   check) and `python -m pytest tests -q` passes.
2. Run the classical baselines, which set the first leader:
   `python -m msearch run tfidf_word_lr tfidf_wordchar_lr tfidf_wordchar_svm nbsvm_word stack_classical`
3. `python -m msearch analyze <leader>` and write `rounds/round_01.md`.
4. `python -m msearch close-round`, commit.

## Queue after round 1

From the literature survey in `rounds/survey.md`, in order of expected gain
per unit of compute. The candidate files exist; none is scored.

| Round | Candidates | Where |
|---|---|---|
| 1 | `tfidf_word_lr`, `tfidf_wordchar_lr`, `tfidf_wordchar_svm`, `nbsvm_word`, `stack_classical` | Mac, minutes |
| 2 | `emb_bge_small_lr`, `emb_bge_base_lr`, `emb_e5_base_lr`, `emb_gte_base_lr`, `emb_mpnet_lr`, then a stack of the best classical and embedding members | Mac, about a minute each once the encoder is downloaded |
| 3 | `ft_twitter_roberta`, `ft_bertweet_base`, `ft_roberta_base`, `ft_twitter_roberta_hate` | Kaggle GPU |
| 4 | Cross-fit stack of classical, embedding and fine-tuned members | Mac |
| 5 | The best fine-tune with re-initialised top layers, with R-Drop, with more seeds | Kaggle GPU |
| 6 | Large encoders (`vinai/bertweet-large`) | Kaggle GPU |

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
* Kaggle allows two GPU sessions at a time and a weekly GPU quota, both
  shared with the notebook reruns. On 2026-12-03 both sessions were in use.
  Push one job at a time and do not queue behind the notebooks.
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
