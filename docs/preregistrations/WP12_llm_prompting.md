# WP12: do written rules, or rules and examples, change what a language model gets right?

Fixed on 2026-12-30, before any request was sent. It runs when an author has
confirmed the rules (`llm_study.py confirm-rules`) and has agreed that dataset
posts may go to Anthropic's API. Until then nothing below has been tried on a
post. A later change is an amendment at the end of this file.

## Questions

1. **Accuracy.** For the same model and the same posts, does giving it the
   annotation rules raise accuracy over a one-sentence definition, and do
   labelled examples add to the rules?
2. **Word reliance (K2).** The nine trained classifiers raise false alarms on
   harmless posts that hold a strong word and miss extremist posts that hold
   none (WP11, T1 and T2). Is that gap smaller for a language model, and does
   it shrink when the model is told the rules?

## Models and settings

`claude-opus-5-6` (the main result), `claude-sonnet-5-6` and
`claude-haiku-5-5` (does size matter), and `claude-fable-5-2` if the authors
want it. Effort `medium` for all, 8,000 output tokens at most, no sampling
parameters (these models accept none), Message Batches, answers forced into a
JSON schema. The answer gives, in this order: the deciding rule (not in the
zero-shot arm), up to five words of the post, the label, and a probability from
0 to 100. The label is used as given; no threshold is fitted.

## Arms

| Run | What the model is told |
|---|---|
| `zero` | WP10's one-sentence definition |
| `rules` | `docs/annotation_rules/rules.md`, word for word |
| `examples` | the rules and 36 labelled training posts, one per ruling and side (`data/llm/examples_v1.csv`) |
| `rules-repeat` | `rules` again: how much answers move by themselves |
| `rules-shuffled` | `rules` on the test posts with their words in random order: how much of the answer the words alone carry |

All arms get the same note on the words the dataset's cleaning step replaced,
so the arms differ only in the rules and examples. The examples were drawn once
(seed 30) from training posts with 4 to 40 words, leaving out any that share
half their words with a post to be judged or with another example. All 36 are posts whose
label the rules changed, because only those carry the code of the rule that
decided them, so they are harder than a random post. The prompts
are not revised after an answer on a counted post has been seen; a five-post
pilot on validation posts checks format and cost only.

## Posts and labels

1,059 posts: the 765 test posts and the 294 new posts of WP13. Two sets of
labels, always reported apart:

1. **The two annotators' settled labels** (WP13, up to 600 posts). The primary
   set: people set them independently of any model.
2. **The study's test labels (v2).** Secondary, and biased towards Claude:
   Claude models helped apply these same rules to labels v2, so a high score
   here partly measures Claude agreeing with Claude.

## Analysis

- Accuracy, precision, recall, F1 and Cohen's kappa per run, with 95% intervals
  over families of near-copies. A refusal or an unusable answer after three
  tries counts as wrong, and their number is reported.
- `rules` against `zero` and `examples` against `rules`: exact McNemar tests,
  Holm-corrected over all models within one set of labels. An arm is said to
  help only if its corrected p is below .05.
- Word reliance: T1 (false-positive rate with a strong word minus without) and
  T2 (miss rate without minus with), defined as in WP11, for every run. The gap
  is said to be gone only if its interval includes zero and lies below the
  smallest gap of the nine classifiers; otherwise it is reported as it is.
- Against technique 11 on the test split: McNemar, on labels v2, with the bias
  above stated beside it.

## What it cannot show

- A hosted model gives no word-level SHAP run, so it has one of the two
  artifacts and takes no part in RQ2 to RQ4. The words it names are its own
  account. For Qwen3-4B, WP10 found that account faithful on posts the model
  called extremist and uninformative on the others.
- The posts are public and may be in the models' training data.
- One family of models. WP10's Qwen3-4B, run on our own GPU, is the check from
  outside it.

## Privacy

Author decision 6 (2026-11-04) kept dataset text away from hosted services;
this study needs the authors to lift it for these 1,100 public posts
(1,059 judged, 36 examples, 5 for the pilot). The
Batches API stores requests and results for 29 days. Requests, raw answers and
named words stay in `external/llm/`; only ids, labels, probabilities and rule
codes are committed.
