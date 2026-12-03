# Survey: what improves a classifier on about 5,000 noisy, imbalanced short posts

Web survey of 2026-12-03, made to seed the loop's queue. It is a list of leads,
not of findings: the loop tests each one on this dataset.

How far to trust each claim: **[read]** was read on the linked page,
**[snippet]** was seen only in a search result, **[memory]** is recalled and
unverified, **[estimate]** is arithmetic or a guess. Numbers in brackets are
the sources at the end.

## Leads, by expected gain per unit of compute

| # | Lead | Evidence | Cost | Loop's plan |
|---|---|---|---|---|
| 1 | Audit the training labels the models are most confidently wrong about | Ranking by out-of-sample loss beat more complex detectors by 9 to 36 AUPRC points on real label errors [read, 10]. Automatic removal did not beat training on the noisy set [read, 9]. | No compute; annotator time | The loop lists these posts (`msearch analyze`); relabelling is the annotators' call, not the loop's. |
| 2 | Tweet-domain encoder, base size (`vinai/bertweet-base`) | On the competition data, 10-fold CV accuracy: BERTweet-base 0.8222, Twitter-RoBERTa-base 0.8124, RoBERTa-base 0.8098 [read, 1]. About one point, inside the fold spread. | One GPU job | Round 3 |
| 3 | Hate-pretrained checkpoint (`cardiffnlp/twitter-roberta-base-hate-latest`). Carries labels from other datasets. | Best base-size CV accuracy on the competition data (0.8422 against 0.8124), but lower test accuracy and the worst calibration [read, 1]. | One GPU job | Round 3, marked as using external labels |
| 4 | Stable fine-tuning recipe: bias-corrected AdamW, learning rate 1e-5 to 3e-5, 10% warm-up, 10 to 20 epochs | Against the default recipe on small sets: RTE 50.9 to 67.3, MRPC 84.0 to 90.3, with far less spread [read, 6]. Three epochs is too few at 1,000 examples [read, 7]. | Built into every fine-tune | Default recipe |
| 5 | No class weights; threshold chosen on out-of-fold probabilities | 0.8566 without weights against 0.8473 with, over 5 seeds [read, 1]. | None | Already the protocol |
| 6 | Cross-fit stack of classical and transformer predictions | Mixed. On the competition data TF-IDF logistic regression alone (0.8505 test) matched a ten-model BERTweet ensemble (0.8425) [read, 1], which suggests the two make different errors. | Minutes once predictions exist | Rounds 1 and 4 |
| 7 | Frozen sentence embeddings into logistic regression (`bge`, `e5`, `gte`, `all-mpnet`) | Weak for toxicity on their own [snippet, 20]. Value is as stack members. | Minutes each | Round 2 |
| 8 | NB-SVM | Usually within a point of TF-IDF logistic regression [memory]. | Seconds | Round 1 |
| 9 | Re-initialise the pooler and top 1 to 3 layers | At 1,000 examples: RTE 62.5 to 65.6, MRPC 80.5 to 84.6 [read, 7]. Gap narrows with longer training. | None extra | Round 5 |
| 10 | R-Drop | BERT-base GLUE average 82.85 to 84.06 [read, 11]. Clean benchmarks only. | Twice per step | Round 5 |
| 11 | Identity-swap augmentation | The competition ensemble changed 11.9% of predictions when identity terms were swapped [read, 1]. No evidence of an accuracy gain. | One job | Later, for the identity false-positive rate |
| 12 | Larger encoders (`vinai/bertweet-large`) | Best encoder on the competition data: CV 0.8444 against 0.8222 for base, test 0.8611 against 0.8425 [read, 1]. | GPU, several times a base model | Round 6 |
| 13 | Continued masked-language-model pretraining on in-domain text | 0.5 to 3 points typical [memory]. The parent corpus may contain this dataset's test posts. | Hours | Later |
| 14 | LoRA-tuned local LLM | On 6,000 tweets, macro-F1 85.6 for a fine-tuned 8B model against 84.4 for a tweet RoBERTa-large; zero-shot 75.0 [read, 13]. | GPU, long | Last |

Deprioritised: SetFit (evidence is few-shot only [snippet, 23]); ModernBERT
(behind DeBERTaV3 on classification and sensitive to the learning rate
[read, 16]); layer-wise learning-rate decay and Mixout ("less consistent"
[read, 7]); adversarial training (about one point on BERT-base GLUE
[snippet, 25]); EDA and back-translation ("fail to consistently improve"
pretrained transformers [read, 27]; on the competition data removing
augmentation raised test accuracy from 0.8425 to 0.8638 [read, 1]).

## Label noise

No noise-handling method (co-teaching, noise matrix, label smoothing) improved
BERT's best accuracy; the best case was under 4% on injected noise and under
1.5% on feature-dependent noise, and some methods hurt [read, 8]. On
annotator-style noise the gains were small and inconsistent, and the authors
suggest the "noise" is task ambiguity [read, 9]. Early stopping and a label
audit (lead 1) are what is left.

## How to run the search without fooling ourselves

* The standard error of an accuracy near 0.90 is about 1.1 points on 765 posts
  and about 0.5 points on 3,568 out-of-fold posts [estimate]. The best of 30
  configurations on validation would be inflated by roughly two standard
  errors if they were independent [estimate].
* Select on out-of-fold training accuracy; look at validation once per
  shortlisted model, and at test once.
* Keep near-duplicates in the same fold; grouping changed the results on the
  competition data [read, 1].
* Variation from the data split is larger than from the weight initialisation
  [read, 29], and seed variance of a fine-tune is substantial [snippet, 30]:
  screen on 2 seeds, confirm on 5 or more [estimate].

## What is public about this dataset

The competition and dataset pages could not be read by the survey [4], and it
found no winners' write-up. The one detailed public write-up [1] works on
3,000 posts with a test set of 749 at 16.4% extremist, so always answering
"non-extremist" scores 0.836 there; its cross-validation numbers are the more
comparable ones. Its best results: a 10-fold BERTweet-base ensemble at 0.8425
test accuracy, BERTweet-large at 0.8611, TF-IDF logistic regression at 0.8505
[read, 1]. A public notebook fine-tunes `microsoft/deberta-v3-base` but
scores it on its own training data [read, 2].

## Sources

1. <https://github.com/zulqarnainalipk/date-extremism-detection> (`docs/RESULTS.md`)
2. <https://github.com/avikds/Kaggle-Notebooks-Avik/blob/main/social-media-extremism-detection-challenge.ipynb>
3. <https://huggingface.co/datasets/aditya-anthony-vishnu/DigitalExtremismDetectionCuratedDataset>
4. <https://www.kaggle.com/competitions/social-media-extremism-detection-challenge>
5. <https://arxiv.org/abs/2307.01680>
6. <https://arxiv.org/abs/2006.04884>
7. <https://arxiv.org/abs/2006.05987>
8. <https://arxiv.org/abs/2204.09371>
9. <https://arxiv.org/abs/2305.16337>
10. <https://arxiv.org/abs/2205.12702>
11. <https://arxiv.org/abs/2106.14448>
12. <https://arxiv.org/abs/2005.02439>
13. <https://arxiv.org/abs/2411.19832>
16. <https://arxiv.org/abs/2504.08716>
20. <https://huggingface.co/spaces/mteb/leaderboard>
23. <https://huggingface.co/blog/setfit>
25. <https://arxiv.org/abs/1909.11764>
27. <https://arxiv.org/abs/2010.01764>
29. <https://arxiv.org/abs/2103.03098>
30. <https://arxiv.org/abs/2002.06305>
