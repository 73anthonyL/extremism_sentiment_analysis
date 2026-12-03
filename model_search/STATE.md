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
per unit of compute:

1. Frozen sentence-embedding encoders into logistic regression, as stack members.
2. Fine-tuned tweet-domain encoders (BERTweet-base, Twitter-RoBERTa) with a
   stable recipe: small learning rate, warm-up, 10+ epochs, no class weights.
3. Cross-fit stack of classical and transformer out-of-fold predictions.
4. Re-initialised top layers, R-Drop.
5. Large encoders on the Kaggle GPU.

## Smoke test, for the record

On the committed split v1 the whole path was exercised under
`external/model_search_smoke/` (not results): five classical candidates, one
promotion, the refusals, round closing, and the unseal.
