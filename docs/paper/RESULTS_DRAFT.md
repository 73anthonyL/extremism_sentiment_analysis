# Results, challenges and framework: first draft

Status: revised 2026-12-04 for dataset v2 (5,098 posts on label version
v2), written from the committed artifacts.
The first draft (2026-11-04) described the 2,999-post dataset on the
original labels; its text and results are at tag `results-labels-v1`, and
no number from it is carried over. It covers the paper's Results (RQ1 to RQ4),
the "Why this is hard" section (C3) and a short framework-usability section
(C1). The Introduction, Data, Models and Attribution-method sections are not
drafted here.

How numbers are bound. Every number taken from an artifact is written as
`value [Cnnn]`, where `Cnnn` is a row of `docs/paper/CLAIMS.md` naming the
artifact, the row selector and the column. `python3 tools/check_claims.py`
checks each value against its artifact and checks that the value printed
next to each id here is the claim's value, so a number changed in this text
without its claim fails. Footnotes give the artifact paths. Numbers that are
protocol constants rather than results (top-50, k in {1, 3, 5, 10}, alpha
0.05, the 19-row McNemar rule of thumb from the plan, section and technique
numbers) are not claims. The bracketed labels are claim ids, not
citations. Citations are author-year in parentheses and are listed under
References at the end; every one is an entry of `docs/RELATED_WORK.md`.

Items that need an author decision or a result that does not exist yet are
marked **TODO(author)**. All category-level results (RQ2, RQ3, RQ4 and the
RQ2-RQ4 relation in section 8.3) use the lexicons frozen at WP3
(2026-11-04): slurs from HurtLex (Bassignana et al., 2018); the identity
and framing lists are unchanged (`data/lexicons/README.md`). No slur is
quoted in this text.

Scope, stated once for every section below: labels are post-level and
features are text-only. The classifiers detect extremist content in a single
post. They do not detect accounts, intent or radicalization over time, and
nothing here supports a claim about those. This differs from work that also
uses user and network signals (Ferrara et al., 2016) or models user-level
radicalisation influence (Fernandez et al., 2018).

Technique names used throughout: 01 word TF-IDF + logistic regression (LR);
02 word TF-IDF + linear SVM; 03 word TF-IDF + single-layer perceptron (SLP);
04 character TF-IDF + linear SVM; 05 word+character TF-IDF + linear SVM;
06 FastText embeddings + LR; 07 fine-tuned Twitter-RoBERTa (one seed);
11 a logit-pooled ensemble of fine-tuned transformer members, each of
which is itself the average of three seeds; 12 fine-tuned RoBERTa-base (one
seed), which repeats 07's recipe from the general-domain checkpoint and is
the pretraining control for it. 01 to 06 are "classical", 07, 11 and 12
"transformer". A tenth model, 14, is a zero-shot instruction-tuned LLM that
was not trained on this dataset; it is audited outside the comparison, with
Holm families of its own, and is not one of the nine (sections 5, 6.5, 8.1
and 10). The classical techniques use the feature families
surveyed by Schmidt and Wiegand (2017) (word and character n-grams,
embeddings); character n-grams on tweets go back at least to Waseem and
Hovy (2016). 07 fine-tunes cardiffnlp's twitter-roberta-base-hate-latest
checkpoint, whose model card cites Antypas and Camacho-Collados (2023).
The Twitter-RoBERTa lineage itself goes back to TweetEval (Barbieri et al.,
2020). **TODO(author):** the hate-latest checkpoints are fine-tuned from the
TimeLMs `twitter-roberta-*-2022-154m` checkpoints; consider citing Loureiro
et al. 2022 (TimeLMs) after adding a verified entry to
`docs/RELATED_WORK.md`. **TODO(author):**
`docs/RELATED_WORK.md` has no entry for TF-IDF, logistic regression, linear
SVMs, the perceptron, FastText embeddings or logit pooling; add references
there before citing them. The data are 5098 [C814] posts on one frozen split (3568 [C817]
training posts); the test split has 765 [C818] posts (559 [C815] non-extremist,
206 [C816] extremist) and is evaluated once per technique.[^data] The labels
are the annotators' labels after one revision against written case rulings:
541 [C770] labels were changed or assigned for the first time, 98 [C771] of
them on posts first marked unusable, and the two annotators checked every
one of them.[^labels]

[^data]: `results_summary/foundation/dataset_manifest.json`,
    `results_summary/foundation/split_label_distribution.csv`.

[^labels]: `data/labels/labels_v2_record.json` (keys `changed_rows`,
    `unusable_posts`, `annotator_review`); the rulings are
    `data/labels/case_rulings_v1.json`. The revision's proposals came from
    three reads by language models; a label changed only where two reads
    agreed, a ruling justified it and the third read did not overrule it.
    The record holds the annotators' statement of their check, not a per-row
    record of it.

---

## 5. RQ1: How accurate are the models, and which gaps are real?

Table 1 gives the test metrics at each technique's validation-locked
threshold. Accuracy runs from 0.827 [C011] (03) to 0.907 [C036] (11). We call one
technique more accurate than another only when the exact McNemar test on
discordant posts (McNemar, 1947), the test Dietterich (1998) recommends
when each learner is trained once, is significant
after Holm correction (Holm, 1979) over all 36 [C057] pairs.[^rq1]

**Table 1.** Test metrics (one evaluation per technique).[^t1]

| Technique | Accuracy | Balanced acc. | Macro F1 | ROC-AUC | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|---|
| 01 LR word TF-IDF | 0.838 [C001] | 0.725 [C002] | 0.756 [C003] | 0.899 [C004] | 0.805 [C005] | 17 [C041] | 107 [C042] |
| 02 SVM word TF-IDF | 0.856 [C006] | 0.788 [C007] | 0.805 [C008] | 0.892 [C009] | 0.793 [C010] | 36 [C043] | 74 [C044] |
| 03 SLP word TF-IDF | 0.827 [C011] | 0.790 [C012] | 0.785 [C013] | 0.884 [C014] | 0.760 [C015] | 72 [C045] | 60 [C046] |
| 04 SVM char TF-IDF | 0.850 [C016] | 0.756 [C017] | 0.784 [C018] | 0.898 [C019] | 0.815 [C020] | 23 [C047] | 92 [C048] |
| 05 SVM word+char TF-IDF | 0.860 [C021] | 0.779 [C022] | 0.804 [C023] | 0.896 [C024] | 0.807 [C025] | 25 [C049] | 82 [C050] |
| 06 LR FastText | 0.833 [C026] | 0.743 [C027] | 0.765 [C028] | 0.883 [C029] | 0.758 [C030] | 35 [C051] | 93 [C052] |
| 07 Twitter-RoBERTa | 0.885 [C031] | 0.846 [C032] | 0.852 [C033] | 0.938 [C034] | 0.870 [C035] | 39 [C053] | 49 [C054] |
| 12 RoBERTa-base | 0.878 [C741] | 0.848 [C742] | 0.846 [C743] | 0.933 [C744] | 0.865 [C745] | 48 [C746] | 45 [C747] |
| 11 Pooled ensemble | 0.907 [C036] | 0.858 [C037] | 0.876 [C038] | 0.965 [C039] | 0.918 [C040] | 20 [C055] | 51 [C056] |

[^t1]: Metrics: `results_summary/<TECHNIQUE>/metrics_test.json`, keys
    `accuracy`, `balanced_accuracy`, `f1_macro`, `roc_auc`, `pr_auc`.
    FP and FN: `results_summary/rq/rq1_error_overlap.csv`.

Most errors are missed extremist posts. Of the 206 [C816] extremist test
posts the classical techniques miss between 60 [C046] (03) and 107 [C042] (01),
and the transformers between 45 [C747] (12) and 51 [C056] (11); only 03 and 12
make more false positives than false negatives.

11 [C058] of the pairs clear Holm-corrected significance (Table 2): the
ensemble (11) against each of the six classical techniques, 07 against 01,
03 and 06, and 12 against 03 and 06. No pair of classical techniques is
distinguishable on this split; the largest classical row gaps are 22 [C088]
and -25 [C094] rows (02 vs 03 at 22 [C096], 03 vs 05 at -25 [C095]), and the
smallest Holm p among the 15 classical pairs is 0.20 [C097]. The three
transformers are not distinguishable from one another either. The ensemble
leads 07 by 17 rows and 12 by 22 (07 vs 11: row gap -17 [C080], 47 [C081]
discordant posts; 11 vs 12: row gap 22 [C761], 60 [C762] discordant posts).
Tested alone, both gaps would pass at 0.05 (p = 0.019 [C764] and
0.0062 [C765]); in a family of 36 they do not (Holm p = 0.35 [C082] and
0.15 [C763]). 07 and its pretraining control 12 differ by 5 [C758] rows
(Holm p = 1.0 [C760]). Against the classical techniques a single transformer
has more correct posts in every pair, but the gap survives Holm only in the
five pairs above: 04 vs 07 does not (row gap -27 [C068], Holm p = 0.23 [C070]),
nor does 05 vs 07 (row gap -19 [C768], Holm p = 1.0 [C769]) or 01 vs 12 (row
gap -31 [C766], Holm p = 0.10 [C767]). The discordant count decides together
with the row gap: 05 vs 11 and 01 vs 07 have the same row gap, -36 [C074] and
-36 [C748], with 82 [C075] and 108 [C749] discordant posts, and Holm p =
0.0026 [C076] and 0.018 [C750].[^rq1]

**Table 2.** Holm-significant McNemar pairs, and the three transformer
pairs. Row gap is the first technique's correct posts minus the second's.[^t2]

| Pair | Row gap | Discordant | Holm p |
|---|---|---|---|
| 01 vs 07 | -36 [C748] | 108 [C749] | 0.018 [C750] |
| 01 vs 11 | -53 [C059] | 91 [C060] | 6.7e-7 [C061] |
| 02 vs 11 | -39 [C062] | 95 [C063] | 0.0025 [C064] |
| 03 vs 07 | -44 [C084] | 122 [C751] | 0.0026 [C083] |
| 03 vs 11 | -61 [C065] | 115 [C066] | 3.6e-7 [C067] |
| 03 vs 12 | -39 [C752] | 119 [C753] | 0.012 [C754] |
| 04 vs 11 | -44 [C071] | 84 [C072] | 5.2e-5 [C073] |
| 05 vs 11 | -36 [C074] | 82 [C075] | 0.0026 [C076] |
| 06 vs 07 | -40 [C085] | 120 [C086] | 0.0096 [C087] |
| 06 vs 11 | -57 [C077] | 101 [C078] | 3.6e-7 [C079] |
| 06 vs 12 | -35 [C755] | 115 [C756] | 0.037 [C757] |
| 07 vs 11 (not significant) | -17 [C080] | 47 [C081] | 0.35 [C082] |
| 07 vs 12 (not significant) | 5 [C758] | 67 [C759] | 1.0 [C760] |
| 11 vs 12 (not significant) | 22 [C761] | 60 [C762] | 0.15 [C763] |

[^t2]: `results_summary/rq/rq1_mcnemar_pairs.csv`, columns
    `accuracy_gap_rows`, `n_discordant`, `holm_p`; the uncorrected p is
    `mcnemar_p`.

[^rq1]: `results_summary/rq/rq1_mcnemar_pairs.csv`.

522 [C091] test posts are classified correctly by all nine techniques and
21 [C089] are misclassified by all nine, 17 [C090] of them extremist: the
errors every technique shares are mostly false negatives. 03 has the
most errors no other technique makes (21 [C092]; the maximum over techniques
is 21 [C093]), and 02 has none (0 [C098]).[^err]

[^err]: `results_summary/rq/rq1_shared_errors.csv`,
    `results_summary/rq/rq1_error_overlap.csv`.

Outside the comparison. A zero-shot instruction-tuned LLM (14,
Qwen/Qwen3-4B-Instruct-2507 [C996], preregistered as WP10) was audited through the same contract with
a Holm family of its own. Nothing is trained: P(extremist) comes from the
log-probabilities of its two answer tokens under one fixed prompt, and only
the threshold is set on validation (0.94 [C871], validation accuracy 0.750 [C876]). On
test it reaches accuracy 0.774 [C867] (ROC-AUC 0.848 [C877]), with 127 [C868] false
positives and 46 [C869] false negatives (recall 0.777 [C870]). It is below every
trained technique, with row gaps of -41 [C872] to -102 [C873], and all 9 [C875] of its
pairs are Holm-significant (largest adjusted p 0.0075 [C874]).[^wp10a] This is one
prompt, one model and one decoding setting, and a zero-shot result is not a
statement about architectures.

[^wp10a]: `results_summary/14_ZERO-SHOT-LLM_SELF-EXPLAIN/metrics_test.json`,
    `metrics_validation.json`, `best_config.json`;
    `results_summary/rq/rq1_mcnemar_pairs_outside_comparison.csv`;
    `docs/preregistrations/WP10_zero_shot_llm.md`.

RQ1 reading. The ensemble is more accurate than every classical technique on
this split; 07 is more accurate than 01, 03 and 06, and 12 than 03 and 06.
No ordering among the three transformers and none among the six classical
techniques is established. In particular the pretraining control is not
distinguishable from 07, so on this split pretraining on hate-speech tweets
buys no measurable accuracy; section 7 asks whether it changes what the
model relies on. Every other ordering in Table 1 is descriptive, and all of
them hold for this one split; cross-dataset evaluation of hate-speech
detectors (Antypas and Camacho-Collados, 2023) is the setting in which they
would have to be re-examined.

---

## 6. RQ2: What does each model rely on?

### 6.1 The attribution pipeline recovers known coefficients

Before any cross-model claim, the SHAP pipeline (Lundberg and Lee, 2017;
a partition explainer over a word-level text masker, one method for every
technique) was checked against the coefficients of the word-level logistic
regression (01). The Partition explainer computes Owen values (Owen, 1977),
applied recursively over the masker's hierarchy and approximated under the
max_evals budget, not exact Shapley values (Shapley, 1953). One masker and
one explainer are fixed for every technique because different value
functions give different "Shapley values" (Sundararajan and Najmi, 2020).
The masker replaces masked words with a fixed token ("..."), a
fixed-baseline intervention rather than a conditional expectation (Janzing
et al., 2020; Sundararajan and Najmi, 2020). A word-level masker also puts
classical and subword transformer attributions on the same vocabulary,
following the adaptation of SHAP to BERT inputs by Kokalj et al. (2021).
The check is motivated by SHAP's linear-model result (Lundberg and Lee,
2017), whose exact identity does not hold for a probability-output LR with
word masking, so a weaker property is tested. The
preregistered bars are Spearman of at least 0.80 [C190] between mean
attribution and coefficient, and top-50 sign agreement of at least
0.90 [C191]. On the test run 01 reaches Spearman 0.801 [C100] with sign
agreement 1.00 [C102] and passes (passed: true [C192]). On the validation
run it reaches 0.775 [C101] with sign agreement 1.00 [C103] and does not pass
(passed: false [C193]). Restricted to words seen in at least two explained
posts the correlations are 0.898 [C104] and 0.885 [C105] (a diagnostic, not the
pass rule). The bar was not moved and the anchor was not re-tuned. Under an
amendment written before any cross-model attribution result on this dataset
was computed, the gate is the anchor's test run, the validation miss is
printed on every report card, and the comparisons that use validation runs
(the stability results of Section 7.2) are reported as not covered by the
pipeline check.[^wp2]

The miss was examined against ground truth. A linear model's logit
decomposes exactly into per-word contributions (coefficient times TF-IDF
value, with an n-gram's contribution shared equally by its words), so the
attributions can be compared with the model's own decomposition one post at
a time. The median within-post Spearman between the two is 0.946 [C194] on the
test run and 0.939 [C195] on the validation run: inside a post the explainer
follows the model about equally closely on both splits. The coefficient
check asks a different question, whether a word's mean attribution across
posts tracks its unigram coefficient. In this model the n-grams, which are
most of the features, carry 0.75 [C196] of the absolute weight, so a unigram
coefficient describes less of what a word does. Among the words whose
absolute coefficient is above the median, the correlation is 0.899 [C197] on
the test run and 0.893 [C198] on the validation run. Below the median it is
0.395 [C199] and 0.353 [C298]. The miss is therefore confined to weakly weighted
words, whose mean attribution is dominated by the n-grams they occur in. It
is a property of the check on this model and not a loss of explainer
fidelity, and it does not reach the top-50 words that the category shares
below are computed from.[^wp2x]

The FastText LR (06), whose coefficients act on embedding dimensions rather
than words, was planned as a calibration point and not as a gate. It reaches
0.890 [C106] and 0.882 [C107] with sign agreement 1.00 [C109], and passes on both
runs (passed: true [C108] and true [C299]). This check is related to, but distinct from, the model- and
label-randomization sanity checks of Adebayo et al. (2018), which were not
run.

[^wp2]: `results_summary/01_LOG-REG_TF-IDF/attributions/shap-partition_{test,validation}_seed30__coefficient_check.json`;
    `results_summary/06_FASTTEXT-EMB_LOG-REG/attributions/shap-partition_{test,validation}_seed30__coefficient_check.json`;
    the amendment is in `docs/RESEARCH_PLAN.md` (RQ2 precondition, 2026-12-03).

[^wp2x]: `results_summary/01_LOG-REG_TF-IDF/attributions/shap-partition_{test,validation}_seed30__exact_contribution_check.json`,
    written by `tools/exact_contributions.py`. It is a diagnostic and gates nothing.

### 6.2 The attributions name words the models need

A deletion test checks that each technique's top-attributed words matter to
that technique. It is close to ERASER's comprehensiveness, the probability
change when the top-k tokens are removed (DeYoung et al., 2020). Without
retraining, part of the probability drop can come from the edited text
being off the training distribution, which remove-and-retrain (Hooker et
al., 2019) controls for and this test does not. Comparing against random
deletion of the same number of words (the baseline below) partly controls
for it, since both arms edit the post by the same amount. For
each test post, the k words with the highest positive
attribution toward extremist are deleted and the drop in p(extremist) is
compared with deleting k random words of the same post (5 [C257] seeds). The
comparison is on the test posts all nine techniques explained (194 [C386] to
200 [C200] per technique, because a post in which a technique gives no word a
positive attribution is left out for that technique). On these posts top-k
deletion lowers p(extremist) more than random deletion for every technique
at every k (largest Holm-adjusted Wilcoxon p 8.9e-17 [C248] over the 36 [C251] rows;
restored predictors match the committed probabilities within 0.0066 [C252]).
Deletion recovers 0.44 [C249] to 0.80 [C250] of the summed SHAP value of the deleted
words. Table 3 gives k = 1.[^faith]

**Table 3.** Deletion faithfulness at k = 1 on the shared test posts.
Margin is mean drop (top-1) minus mean drop (random). These are descriptive
per technique; no test compares techniques.[^faith]

| Technique | Posts | Margin | Median paired diff. | Margin, flagged posts (n) | Share top-1 > random |
|---|---|---|---|---|---|
| 01 | 200 [C200] | 0.051 [C201] | 0.038 [C202] | 0.087 [C203] (31 [C204]) | 0.99 [C205] |
| 02 | 200 [C206] | 0.064 [C207] | 0.050 [C208] | 0.090 [C209] (48 [C210]) | 0.98 [C211] |
| 03 | 200 [C212] | 0.021 [C213] | 0.019 [C214] | 0.022 [C215] (61 [C216]) | 0.99 [C217] |
| 04 | 200 [C218] | 0.057 [C219] | 0.050 [C220] | 0.091 [C221] (32 [C222]) | 0.98 [C223] |
| 05 | 200 [C224] | 0.061 [C225] | 0.048 [C226] | 0.094 [C227] (39 [C228]) | 0.99 [C229] |
| 06 | 198 [C230] | 0.053 [C231] | 0.034 [C232] | 0.104 [C233] (37 [C234]) | 1.00 [C235] |
| 07 | 199 [C236] | 0.067 [C237] | 0.002 [C238] | 0.198 [C239] (47 [C240]) | 0.79 [C241] |
| 11 | 195 [C242] | 0.068 [C243] | 0.005 [C244] | 0.206 [C245] (43 [C246]) | 0.87 [C247] |
| 12 | 194 [C386] | 0.086 [C387] | 0.011 [C388] | 0.177 [C389] (56 [C390]) | 0.85 [C391] |

[^faith]: `results_summary/rq/rq2_faithfulness.csv`, rows
    `population=shared` (Table 3: `k=1`).

For the transformers the effect is concentrated in the posts they flag.
Across k their median paired difference is 0.002 [C253] to 0.011 [C254] (07),
0.005 [C255] to 0.008 [C256] (11) and 0.011 [C330] to 0.061 [C331] (12), against 0.019 [C332] to
0.158 [C333] for the classical techniques, while their margin on flagged posts
at k = 1 (0.198 [C239], 0.206 [C245] and 0.177 [C389]) is above every classical
technique's (0.022 [C258] to 0.104 [C259]). The test shows that the attributions find
words the models use, not that the models are right to use them.
**TODO(author):** `docs/RELATED_WORK.md` has no entry for the
Wilcoxon signed-rank test, Fisher's exact test or the percentile bootstrap,
all used below; add references there before citing them.

### 6.3 Category shares

Table 4 gives, for each technique's whole-model test run, the share of
positive attribution mass in the top 50 words that falls in each lexicon
category. Every share carries, in brackets, its across-run standard
deviation (test run versus validation run), as the decision rules require;
the last column adds a post-level bootstrap SD for the identity share.

**Table 4.** Share of positive attribution mass in the top 50 words, test
run, with across-run SD in brackets. Lexicons frozen at WP3 (slurs from
HurtLex, `data/lexicons/README.md`).[^t4]

| Technique | Posts explained | Extremist framing (SD) | Identity term (SD) | Slur (SD) | Topical (SD) | Identity SD, bootstrap |
|---|---|---|---|---|---|---|
| 01 | 765 [C110] | 0.000 [C111] (0.000 [C260]) | 0.263 [C112] (0.008 [C114]) | 0.005 [C276] (0.001 [C277]) | 0.732 [C113] (0.009 [C261]) | 0.023 [C115] |
| 02 | 765 [C116] | 0.000 [C117] (0.000 [C262]) | 0.309 [C118] (0.001 [C120]) | 0.019 [C278] (0.001 [C279]) | 0.672 [C119] (0.002 [C263]) | 0.037 [C121] |
| 03 | 765 [C122] | 0.000 [C123] (0.000 [C264]) | 0.130 [C124] (0.040 [C126]) | 0.000 [C280] (0.000 [C281]) | 0.870 [C125] (0.040 [C265]) | 0.056 [C127] |
| 04 | 765 [C128] | 0.000 [C129] (0.000 [C266]) | 0.624 [C130] (0.008 [C132]) | 0.022 [C282] (0.002 [C283]) | 0.354 [C131] (0.010 [C267]) | 0.042 [C133] |
| 05 | 765 [C134] | 0.000 [C135] (0.000 [C268]) | 0.589 [C136] (0.010 [C138]) | 0.033 [C284] (0.001 [C285]) | 0.379 [C137] (0.011 [C269]) | 0.045 [C139] |
| 06 | 765 [C140] | 0.000 [C141] (0.000 [C270]) | 0.364 [C142] (0.013 [C144]) | 0.000 [C286] (0.000 [C287]) | 0.636 [C143] (0.013 [C271]) | 0.046 [C145] |
| 07 | 200 [C146] | 0.000 [C147] (0.000 [C272]) | 0.396 [C148] (0.064 [C150]) | 0.029 [C288] (0.005 [C289]) | 0.575 [C149] (0.059 [C273]) | 0.060 [C151] |
| 12 | 200 [C772] | 0.015 [C773] (0.003 [C774]) | 0.558 [C775] (0.030 [C776]) | 0.020 [C777] (0.002 [C778]) | 0.407 [C779] (0.028 [C780]) | 0.060 [C781] |
| 11 | 200 [C152] | 0.000 [C153] (0.000 [C274]) | 0.376 [C154] (0.068 [C156]) | 0.030 [C290] (0.011 [C291]) | 0.594 [C155] (0.057 [C275]) | 0.055 [C157] |

[^t4]: Shares: `results_summary/rq/rq3_reliance_comparison.csv`, rows
    `role=whole`, `split=test`. Posts explained:
    `results_summary/rq/rq2_top_word_support.csv`. Across-run SD:
    `results_summary/rq/rq3_stability.csv`; it is the population SD
    (ddof = 0) over the two runs, that is |test share - validation share| / 2.
    Bootstrap SD: `results_summary/rq/rq2_bootstrap_category_shares.csv`,
    rows `category=identity_term`, `split=test`, `post_set=own`.

The topical category takes 0.35 [C158] to 0.87 [C159] of the positive mass,
and identity terms 0.130 [C124] (03) to 0.624 [C130] (04). The extremist
framing lexicon (seeded from single-word entries of an extremism lexicon)
matches almost none of the top words: among the whole-model test lists only
12's holds a framing word (share 0.015 [C773]), and among 11's members only
member C's does (Table 5).

Identity terms. The RQ2 hypothesis, that the classical models put more mass
on identity terms than the transformers, is not supported: the identity
share does not order the techniques by family. The two character n-gram
models have the largest shares (0.624 [C130] and 0.589 [C136]), the three word
TF-IDF linear models the smallest (0.130 [C124] to 0.309 [C118]), and FastText
and the three transformers lie between (0.364 [C142] to 0.558 [C775]). Under
the preregistered rule (section 5 of the plan: a difference counts if it
exceeds the pooled two-run SD) every pairwise difference counts except 06
vs 07, 06 vs 11 and 07 vs 11. The bootstrap check reported alongside is
stricter. Its intervals are disjoint only for 04 over 01, 02, 03, 06 and
11; 05 over 01, 02, 03 and 06; 12 over 01 and 03; 07 over 03; and 02 over
03. For example 04's interval starts at 0.486 [C783] and 12's at 0.405 [C785],
while 01's ends at 0.286 [C786] and 03's at 0.267 [C788]. So the differences
that pass both checks separate the character n-gram models, and to a lesser
extent 12, from the word TF-IDF models; none separates the classical
techniques as a group from the transformers. Among the transformers, the
general-domain control 12 has a larger identity share than 07 and 11 under
the primary rule only (section 7.1).

Slurs. Slurs take a small share: no test top-50 list holds more than
2 [C293] slur entries, and the slur share of positive mass is at most
0.033 [C292] on test (0.031 [C294] on validation). One racial slur, in two
forms, accounts for all of it: seven whole-model test lists hold one or both
forms with a positive mean attribution, each from at most 3 [C797]
explained test posts. The slur entries in the lists of 03 and 06 have a
negative mean attribution and add nothing to the positive mass. Under the
primary rule most slur differences count, because the two-run SDs of the
slur share are tiny (at most 0.011 [C291]). Under the bootstrap check only
those of 02, 04 and 05 against 06 do: 06's interval ends at 0.000 [C296],
every other interval reaches at least 0.009 [C782], no interval starts above
0.004 [C295], and the largest upper end is 0.064 [C297]. The slur ordering
therefore rests on one slur in a handful of posts, and is not used to judge
the RQ2 hypothesis. The slur list covers HurtLex's conservative English
ethnic and sexual-orientation slurs only; a slur outside it counts as
topical.

Spread. For the six classical techniques the bootstrap SD of the identity
share (0.023 [C115] to 0.056 [C127]) is larger than the two-run SD
(0.001 [C120] to 0.040 [C126]), so the SD the decision rule names understates
post-sampling spread. For the three transformers, which explain 200 posts
per run, the two are of the same size (bootstrap 0.055 [C157] to
0.060 [C151]; two-run 0.030 [C776] to 0.068 [C156]). Lexicon entries that the
word-level masker splits into several
tokens (a space, a hyphen or other punctuation) cannot match a word-level
artifact: the frozen lexicons contain 48 [C820] such entries, 9 [C821] of the
58 slur entries (spaced and hyphenated spellings) and 39 [C822] of the 382
framing entries (hyphenated words such as `neo-nazi`, numeric codes, domain
names and symbols). They still match post text in the RQ4 tools. In the
slur list, the spaced and hyphenated spellings of two families also have a
closed one-token spelling that does match, and two hyphenated compounds
have none; in the framing list the loss is larger and is one more reason
the framing share is near zero.[^cov]
Per the author decision on the section 5 rule, the preregistered two-run SD
stays the primary criterion and the bootstrap intervals are reported
alongside as a stricter check; the text says which differences pass both.

The identity lexicon also misses identity references, though the evidence is
thin. Across the nine top-50 lists there are 47 [C700] candidate
(technique, word) pairs that look like identity references (plurals,
hashtags, group nouns) but are not lexicon entries; they cover 16 [C703]
distinct words, and 39 [C704] of the pairs rest on two explained
posts or fewer. 7 [C702] of the pairs are 11's.[^gaps] They are a review
list, not additions: a term found in a test-split attribution list is not
added to a lexicon that is then used to measure test-split results.

[^gaps]: `results_summary/rq/rq2_identity_top_k_sensitivity.csv`,
    `results_summary/rq/rq2_identity_lexicon_gaps_sensitivity.csv`.

### 6.4 Word-level agreement, without lexicons

Comparing the word tables directly avoids the lexicons. 3 [C160] words are
in the top 50 by positive attribution of all nine techniques: "muslims",
"muslim" and the hashtag "deportthemall", the last from at most
3 [C799] explained posts in any run. A further 6 [C798] are in eight of
the nine lists, among them "islam", "genocide", "immigrants" and "black".
Of the 168 [C162] words that appear in any top-50
list, 75 [C161] appear in one technique's list only.[^agree]

Agreement follows feature family. 01 and 02, two of the three word TF-IDF
linear models, agree closely (Spearman over shared words 0.93 [C163], top-50
Jaccard 0.67 [C164]), as do char and word+char TF-IDF (Spearman 0.87 [C167]) and
the transformers (07 vs 11 0.69 [C165], with top-50 Jaccard 0.49 [C166]; 12
against 07 and 11, 0.49 [C823] and 0.57 [C824]). Across families agreement is
low: 07 against the six classical techniques gives Spearman 0.19 [C168] to
0.26 [C169], 11 gives 0.23 [C170] to 0.31 [C171], and 12 gives 0.26 [C825] to
0.30 [C826]. FastText agrees little even
with the word TF-IDF LR (0.25 [C172]).[^agree] This is disagreement between
models under one explainer. Disagreement between explanation methods on
the same model is documented separately (Krishna et al., 2024), and the
cross-family figures should be read next to that baseline. The closest
cross-architecture precedent (Atanasova et al., 2020) varied both the
explainer and the neural architecture in order to evaluate the explainers;
here the explainer is fixed and the model families vary.

[^agree]: `results_summary/rq/rq2_shared_top_words.csv`,
    `results_summary/rq/rq2_word_agreement_pairs.csv`
    (`spearman_mean_attribution`, `jaccard_top_k_positive`).

The transformers' top words rest on fewer posts. In their own runs,
0.60 [C173] (07), 0.70 [C174] (11) and 0.74 [C827] (12) of the top-50 positive
words occur in a single explained post, against 0.16 [C175] (01) to
0.34 [C176] (04) for the
classical runs. The runs differ in size (200 versus 765 posts), so the same
measure was recomputed on the 200 test posts every technique explained.
There the classical shares rise, to 0.34 [C177] for 01, 0.38 [C181] for 02,
0.38 [C182] for 03, 0.42 [C179] for 06 and 0.48 [C178] and 0.48 [C180] for 04
and 05, and stay below every transformer's.[^support]

Under a post-level bootstrap this share is a replicate spread, not an
interval: resampling shifts it upward (01's own-run point is 0.16 [C175], its
replicate median 0.22 [C184]), although 01's point still lies inside its own
spread (point inside: True [C183]). On paired draws, 07's excess over 01, 02
and 05 has lower bounds of 0.14 [C185], 0.10 [C186] and
0.02 [C187], and its difference from 04 spans 0.00 [C188] to 0.20 [C189]. The
comparison is descriptive.[^support]

[^support]: `results_summary/rq/rq2_top_word_support.csv`;
    `results_summary/rq/rq2_same_post_support.csv` (`post_set=common`,
    `split=test`); `results_summary/rq/rq2_bootstrap_same_post.csv`;
    `results_summary/rq/rq2_rq3_bootstrap_paired_differences.csv`
    (`measure=share_single_post_top_k_positive`).

### 6.5 A zero-shot LLM's own explanations (WP10)

Asking a model which words it relied on is a second route to the same
question, and stated reasons can be unfaithful (Turpin et al., 2023). On the
200 [C878] test posts of its SHAP run, the zero-shot LLM (14) was asked, in the
same conversation as its answer, to list at most five words of the post
that most influenced it. 73 [C879] of the posts were stated extremist at the
locked threshold (for 2 [C896] posts that differs from the model's more
probable answer). It named 893 [C894] words, 18 [C895] of them not in the post.
The analysis and its reading rule were preregistered, with one Holm family
of 8 tests.[^wp10]

Where the model says a post is extremist, the words it names are
informative. 0.56 [C880] of them are among SHAP's top k words for the post,
against 0.29 [C881] expected at random (Holm p = 2.5e-10 [C998]). Deleting them lowers
the model's support for its answer by 0.667 [C885], against 0.262 [C886] for as many
random words (Holm p = 8.1e-9 [C893]), and flips the stated label for 0.70 [C898] of
these posts, against 0.30 [C980]. Deleting SHAP's top words instead lowers
support by 0.803 [C887] (flips 0.84 [C899]), 0.136 [C888] more than the self-named words
(Holm p = 4.1e-4 [C889]). Under the preregistered rule these self-explanations are
faithful at the deletion level and less faithful than SHAP.

Where the model says a post is not extremist, they are not. Overlap with
SHAP's top words is at chance (0.31 [C882] against 0.31 [C883], Holm p = 0.80 [C884]).
Deleting the named words does not lower support (-0.012 [C890], against 0.046 [C891] for
random words and 0.293 [C892] for SHAP's top words; SHAP against self, Holm p =
3.4e-12 [C981]), and the self-versus-random test is significant in the wrong
direction (Holm p = 6.6e-9 [C997]): the words named for a "not extremist" answer
matter less to it than random ones. The model's account of why a post is
not extremist names words its decision does not depend on.

This is one model, one prompt and greedy decoding. Agreement with SHAP is
agreement between two descriptions of the same model, and deletion measures
necessity, not sufficiency. The re-scored originals differ from the
probability artifact by at most 0.0099 [C897], and the committed word table keeps
only the 128 [C999] named words with support of at least two posts.

[^wp10]: `results_summary/14_ZERO-SHOT-LLM_SELF-EXPLAIN/self_explanation_test.json`
    (`counts`, `overlap`, `deletion`, `verification`);
    `docs/preregistrations/WP10_zero_shot_llm.md`.

RQ2 reading. The deletion test supports reading the word tables as what each
model uses. The models share a small core of words, and on this dataset the
core names a community: the three words in every list are two forms of
"Muslim" and an anti-immigration hashtag. Otherwise the techniques rely on
different words, and the split runs along feature family. With the frozen
lexicons, topical words take the largest share of positive mass for 01, 02,
03, 06, 07 and 11 and identity terms for 04, 05 and 12; slurs
and framing words take little; and no category share separates the classical
from the transformer techniques in the direction the RQ2 hypothesis expected. The lexicon
shares measure a plausibility-style alignment with curated word lists, and
the deletion test measures faithfulness; the first does not stand in for
the second (Jacovi and Goldberg, 2020). A zero-shot LLM's own account of
its answers passes the deletion test only for the posts it calls extremist
(section 6.5).

---

## 7. RQ3: Does pretraining or ensembling change that reliance?

### 7.1 Pretraining lineage and pooling

Table 5 compares the single Twitter-RoBERTa (07), its general-domain control
(12), the four members of the ensemble's primary pool, their mean, and the
pooled ensemble (11). Member A, member E and 07 start from cardiffnlp's
Twitter-RoBERTa hate-latest
checkpoints (Antypas and Camacho-Collados, 2023); member B from a model
trained on dynamically generated hate data (Vidgen et al., 2021);
member C from HateBERT, BERT retrained for abusive language (Caselli et al.,
2021); and 12 from RoBERTa-base (Liu et al., 2019), which saw neither tweets
nor hate-speech data. Only 07 and 12 share a training recipe:

* 07 is one seed (30 [C711]) at learning rate 3e-5 [C710], starting from
  cardiffnlp/twitter-roberta-base-hate-latest [C740].
* 12 repeats that recipe (seed 30 [C829], learning rate 3e-5 [C830]) from
  roberta-base [C828]; nothing else differs, so 07 against 12 is the controlled
  lineage contrast.
* Each member of 11 is the average of three seeds (17 [C713], 30 [C714],
  73 [C715] for member A; the same three for B, C and E: 17 [C719], 30 [C720],
  73 [C721]; 17 [C725], 30 [C726], 73 [C727]; 17 [C731], 30 [C732], 73 [C733]).
* Learning rates are set per member: 3e-5 [C712] (A), 3e-5 [C718] (B), 2e-5 [C724]
  (C) and 2e-5 [C730] (E).
* Classification heads differ: pretrained [C716] for A and pretrained [C722] for B, fresh [C728]
  for C and fresh [C734] for E.

**Table 5.** Share of positive attribution mass in the top 50 words, by
transformer, with across-run SD in brackets where two runs exist. Members
are explained on the test sample only (one run each), so they have no
across-run SD.[^t5]

| Model | Checkpoint | Split | Extremist framing | Identity term | Slur | Topical |
|---|---|---|---|---|---|---|
| 07 | cardiffnlp/twitter-roberta-base-hate-latest [C740] | test | 0.000 [C300] (0.000 [C272]) | 0.396 [C301] (0.064 [C150]) | 0.029 [C377] (0.005 [C289]) | 0.575 [C302] (0.059 [C273]) |
| 07 | (same) | validation | 0.000 [C303] | 0.524 [C304] | 0.019 [C378] | 0.457 [C305] |
| 12 | roberta-base [C828] | test | 0.015 [C773] (0.003 [C774]) | 0.558 [C775] (0.030 [C776]) | 0.020 [C777] (0.002 [C778]) | 0.407 [C779] (0.028 [C780]) |
| 12 | (same) | validation | 0.008 [C831] | 0.618 [C832] | 0.024 [C833] | 0.350 [C834] |
| 11 member A | cardiffnlp/twitter-roberta-base-hate-latest [C717] | test | 0.000 [C306] | 0.283 [C307] | 0.028 [C379] | 0.688 [C308] |
| 11 member B | facebook/roberta-hate-speech-dynabench-r4-target [C723] | test | 0.000 [C309] | 0.351 [C310] | 0.028 [C380] | 0.622 [C311] |
| 11 member C | GroNLP/hateBERT [C729] | test | 0.034 [C312] | 0.480 [C313] | 0.029 [C381] | 0.457 [C314] |
| 11 member E | cardiffnlp/twitter-roberta-large-hate-latest [C735] | test | 0.000 [C315] | 0.367 [C316] | 0.024 [C382] | 0.609 [C317] |
| 11 member mean | | test | 0.009 [C318] | 0.370 [C319] | 0.027 [C383] | 0.594 [C320] |
| 11 pooled | | test | 0.000 [C321] (0.000 [C274]) | 0.376 [C322] (0.068 [C156]) | 0.030 [C384] (0.011 [C291]) | 0.594 [C323] (0.057 [C275]) |
| 11 pooled | | validation | 0.000 [C324] | 0.513 [C325] | 0.008 [C385] | 0.480 [C326] |

[^t5]: Shares: `results_summary/rq/rq3_reliance_comparison.csv`, columns
    `share_of_positive_mass__*`. SDs: `results_summary/rq/rq3_stability.csv`
    (ddof = 0 over the two runs, as in Table 4). Recipes and checkpoints:
    `results_summary/07_TWITTER-ROBERTA_FINE-TUNE/best_config.json`,
    `results_summary/12_ROBERTA-BASE_FINE-TUNE/best_config.json` and
    `results_summary/11_MULTI-CHECKPOINT_LOGIT-POOL/best_config.json`
    (`admission`, `component_resolution`,
    `hyperparameters.component_run_configs`).

Pretraining lineage. The hypothesis was that hate-speech pretraining raises
the share of mass on identity terms and slurs relative to a plain RoBERTa
control. For identity terms the controlled contrast points the other way:
07's identity share is 0.396 [C301] on test and 0.524 [C304] on validation,
12's 0.558 [C775] and 0.618 [C832]. The test difference exceeds the across-run
SDs of the two (0.064 [C150] and 0.030 [C776]), which is the preregistered
criterion, and on paired bootstrap draws over the same 200 posts it is
-0.162 [C835] (07 minus 12) with a percentile interval of -0.225 [C836] to
-0.015 [C837], so it passes both checks.[^rq3a] For slurs 07's share is the larger
(0.029 [C377] against 0.020 [C777]), which passes the primary rule only and
rests on one slur in two explained posts (section 6.3). 12 is also the only
whole-model list with a framing word. Each side of the contrast is one
seed, and member A shows how much a rerun can move the share: it starts from
07's checkpoint, yet its identity share is 0.283 [C307] against 07's
0.396 [C301]. The reading is therefore limited to this: on this split the
checkpoint pretrained on tweets and hate speech does not lean on identity
terms more than the general-domain one, and the measured difference is in
the opposite direction.

Members. The gap between member A and 07, two models from the same
checkpoint trained with different seeds and learning rates, is a rough
within-checkpoint noise floor. B (0.351 [C310]) and E (0.367 [C316]) are within
that distance of A; B differs from A only in its checkpoint (same learning
rate, same head policy), which makes A versus B the closest thing to a
controlled contrast among the members. C (0.480 [C313]) is further from A
than the floor, and it also differs in learning rate and head; its list is
the only member list with framing words (0.034 [C312]). All are single runs,
so no lineage reading is drawn from the members.
Per-member differences cannot be claimed under the decision rule, because
each member has one run.

Pooling. The pooled ensemble's identity share is not distinguishable from
07's (0.376 [C322]
against 0.396 [C301] on test; 0.513 [C325] against 0.524 [C304] on validation). The
difference is smaller than the across-run SDs of the two (0.068 [C156] and 0.064 [C150]),
and on paired
bootstrap draws over the same 200 posts it is 0.020 [C327] (07 minus 11) with a
percentile interval of -0.046 [C328] to 0.144 [C329].[^rq3a] The ensemble's share
sits at the member mean (0.370 [C319]) and inside the members' range
(0.283 [C851] to 0.480 [C852]), as the hypothesis expected: pooling moves the
shares to the member mean and does not remove identity-term reliance. It
does not reduce the across-run spread either (the two SDs above). Like 07,
the ensemble has a smaller identity share than 12 (-0.182 [C838], interval
-0.266 [C839] to -0.066 [C840]), with checkpoints, seeds, learning rates, heads
and pooling all different.

[^rq3a]: `results_summary/rq/rq3_stability.csv`;
    `results_summary/rq/rq2_rq3_bootstrap_paired_differences.csv`
    (`measure=identity_share_of_positive_mass`).

Against the classical techniques the transformers do not stand apart. On
paired draws over the same 200 posts, 07's identity share is above 01 and
03 (lower bounds 0.027 [C849] and 0.083 [C336]), 11's is above 03 (lower bound
0.053 [C334]) and below 05 (upper bound -0.002 [C850]), and every other
difference of 07 or 11 from a classical technique includes zero. These
intervals cover post sampling only.[^rq3a]

**TODO(author):** decide whether the member loop also
explains the validation split, which would give members an across-run SD
(a small notebook edit, RESEARCH_PLAN section 3).

### 7.2 Stability across post samples

Ding and Koehn (2021) test whether saliency stays consistent across a
distilled model and under input substitution. Table 6 measures a
different, aggregate notion: whether a technique's word-level ranking,
averaged over posts, is reproduced on a different sample of posts. Each technique has two whole-model runs over
different posts (test and validation). Table 6 gives their agreement on the same post count (200 per
split).

**Table 6.** Test-versus-validation agreement of word attributions on 200
posts per split. The Spearman interval is a post-level bootstrap percentile
interval; Jaccard is shown as a point only, because under the bootstrap it
is a replicate spread.[^t6]

| Technique | Spearman, mean abs. attribution | Bootstrap interval | Top-50 Jaccard (abs.) |
|---|---|---|---|
| 01 | 0.679 [C340] | 0.646 [C341] to 0.741 [C342] | 0.333 [C343] |
| 02 | 0.680 [C344] | 0.635 [C345] to 0.734 [C346] | 0.250 [C347] |
| 03 | 0.739 [C348] | 0.703 [C349] to 0.787 [C350] | 0.370 [C351] |
| 04 | 0.656 [C352] | 0.596 [C353] to 0.694 [C354] | 0.282 [C355] |
| 05 | 0.713 [C356] | 0.688 [C357] to 0.774 [C358] | 0.282 [C359] |
| 06 | 0.695 [C360] | 0.663 [C361] to 0.748 [C362] | 0.190 [C363] |
| 07 | 0.326 [C364] | 0.283 [C365] to 0.424 [C366] | 0.190 [C367] |
| 12 | 0.416 [C841] | 0.348 [C842] to 0.490 [C843] | 0.163 [C844] |
| 11 | 0.384 [C368] | 0.323 [C369] to 0.469 [C370] | 0.205 [C371] |

[^t6]: `results_summary/rq/rq3_bootstrap_split_agreement.csv`, rows
    `post_set=common`; paired differences from
    `results_summary/rq/rq2_rq3_bootstrap_paired_differences.csv`
    (`measure=spearman_mean_abs_attribution`).

The transformers' attributions agree less across post samples than the
classical models'. On paired draws all twelve differences of 07 and 11 from
a classical technique have intervals that exclude zero: the largest upper
bound is -0.214 [C372] for 07's six and -0.171 [C373] for 11's six. The three
transformers do not
separate from one another (07 minus 11 -0.058 [C374], interval -0.110 [C375] to
0.024 [C376]; 07 minus 12, -0.140 [C845] to 0.014 [C846]; 11 minus 12,
-0.095 [C847] to 0.047 [C848]), so pretraining on tweets and hate speech does
not make the word ranking more stable. Top-50
Jaccard does not separate the transformers from FastText (06, 0.190 [C363]).
This is descriptive. It covers post sampling, not the SHAP seed or another
split, and lower agreement may reflect attributions that depend on context,
which a word-level mean over different posts reads as instability, rather
than less reliable explanations.[^t6]

RQ3 reading. With the recipe held fixed, the checkpoint pretrained on
tweets and hate speech puts a smaller share of positive mass on identity
terms than the general-domain control, the opposite of the hypothesis, on
one seed each. The pooled ensemble's identity share is not distinguishable
from the single transformer's and sits at its members' mean. Per-word
claims about any of the three transformers are fragile across post
samples.

### 7.3 Inside the transformers: layer-wise probes (WP9)

SHAP reads a model's inputs and outputs. WP9 looks at the representations in
between, with linear probes (Alain and Bengio, 2017) read against a control
task (Hewitt and Liang, 2019). It was preregistered before notebook 13 was
written (`docs/preregistrations/WP9_layer_probes.md`) and ran once, on
dataset v2. The probed models are the 13 [C1001] fine-tuned runs the
preregistration names (07, and the twelve runs that 11 pools: four
components, three seeds each) and, as the reference for fine-tuning, the
5 [C1002] pretrained checkpoints they started from, loaded without a
classification head and never trained here (07 and 11's `A_anchor` start
from the same checkpoint, which is probed once under each one's text
normalisation). 12 is not in the preregistered set, so WP9 has no probe of a
general-purpose base. For every layer of every model, the mean of a post's
token states is the input of an L2 logistic regression, fitted on the train
split and scored once on the 765 [C1004] test posts, for three targets: the
extremist label, whether the post has an identity-lexicon match
(257 [C1005] test posts do), and a control label that depends only on which
word types the post contains. Before any probe was read, the restored 07 and
the pooled 11 reproduced their committed probabilities on validation and on
test, within the 0.01 [C1003] tolerance. Probe metrics are descriptive, with paired
bootstrap intervals; no test is run on them.[^t73]

**Table 7b.** Test ROC-AUC of the label probe and of the identity-term probe
at the final layer, for the pretrained checkpoint and for the run fine-tuned
from it, with the paired 95% interval of the difference. The rows of 11's
components are the seed-30 runs.[^t73]

| Fine-tuned run (pretrained checkpoint) | Label, pretrained | Label, fine-tuned | Difference (95% interval) | Identity term, pretrained | Identity term, fine-tuned | Difference (95% interval) |
|---|---|---|---|---|---|---|
| 07 (twitter-roberta-base-hate) | 0.911 [C1026] | 0.940 [C1027] | 0.029 [C1028] (0.011 [C1029], 0.050 [C1030]) | 0.874 [C1031] | 0.919 [C1032] | 0.045 [C1033] (0.026 [C1034], 0.067 [C1035]) |
| 11 `A_anchor` (twitter-roberta-base-hate) | 0.911 [C1037] | 0.940 [C1038] | 0.028 [C1039] (0.010 [C1040], 0.049 [C1041]) | 0.874 [C1045] | 0.921 [C1046] | 0.047 [C1047] (0.028 [C1048], 0.069 [C1049]) |
| 11 `B_dynabench` (roberta-hate-speech-dynabench-r4) | 0.884 [C1054] | 0.935 [C1055] | 0.052 [C1056] (0.032 [C1057], 0.074 [C1058]) | 0.857 [C1062] | 0.920 [C1063] | 0.063 [C1064] (0.038 [C1065], 0.089 [C1066]) |
| 11 `C_hatebert` (HateBERT) | 0.911 [C1071] | 0.917 [C1072] | 0.006 [C1073] (-0.008 [C1074], 0.021 [C1075]) | 0.910 [C1079] | 0.923 [C1080] | 0.012 [C1081] (0.002 [C1082], 0.024 [C1083]) |
| 11 `E_twitter_large` (twitter-roberta-large-hate) | 0.896 [C1088] | 0.934 [C1089] | 0.038 [C1090] (0.015 [C1091], 0.063 [C1092]) | 0.939 [C1096] | 0.926 [C1097] | -0.013 [C1098] (-0.032 [C1099], 0.005 [C1100]) |

[^t73]: `results_summary/rq/rq3_layer_probes.csv`,
    `results_summary/rq/rq3_layer_probe_contrasts.csv` and the run record
    `results_summary/rq/rq3_layer_probes_run.json`, checked by
    `tools/layer_probes_report.py --check`. Final-layer values and layer
    ranges are in `results_summary/rq/rq3_layer_probes_summary.csv`, which
    `tools/layer_probes_report.py --write` derives from them.

*The label.* The label is linearly decodable from the first representation
on. A probe on layer 0, the mean of the token embeddings before any
attention, has a test AUC of 0.879 [C1006] to 0.895 [C1007] across the
18 [C1000] model runs. At the final layer the pretrained checkpoints reach
0.884 [C1008] to 0.911 [C1009] and the fine-tuned runs
0.917 [C1010] to 0.943 [C1011]. By the preregistered rule,
fine-tuning added decodable label information at a layer where the paired
interval of the difference lies above zero. At the final layer it does for
07 and, at seed 30, for 11's `A_anchor`, `B_dynabench` and
`E_twitter_large` (Table 7b), and for each of those three components the
lower bound is above zero at all three seeds (smallest 0.010 [C1042],
0.030 [C1059] and 0.014 [C1093]). For `C_hatebert` the seed-30
interval includes zero, which is no detectable change, and two of its three
seeds agree: the lower bounds run from -0.008 [C1076] to
0.001 [C1077], so the third seed's interval clears zero by a
thousandth. The
seed-30 intervals lie above zero at layers 2,8-12 [C1036] for 07,
2,8-12 [C1053] for `A_anchor`, 0,8-12 [C1070] for `B_dynabench`,
4-5,17-18,22-24 [C1104] (of 24) for `E_twitter_large`, and at layer
8 [C1087] alone for `C_hatebert`; no label contrast of any run lies
below zero at any layer. So what fine-tuning on this dataset adds sits
mostly in the upper layers, and it is small next to what the checkpoints
already carry: the largest final-layer gain in Table 7b is 0.052 [C1056], on a
checkpoint that already reaches 0.884 [C1054]. "Pretrained" here means
"before fine-tuning on this dataset". Three of the four checkpoints were
themselves trained on hate-speech data and the fourth, HateBERT, on text
from communities banned for abuse, so none of them is naive about the
domain.

*The control.* The control label can be learned only by memorising which
words a post contains. Its probe's AUC falls with depth in every model, from
0.822 [C1015] to 0.847 [C1016] at layer 0 to 0.582 [C1017] to
0.746 [C1018] at the final layer. The label's selectivity (label AUC minus
control AUC on the same run and layer, paired) has an interval above zero at
every layer of every run (smallest lower bound 0.009 [C1012]) and is
0.165 [C1013] to 0.356 [C1014] at the final layer. The upper
layers keep the label while word identity fades from the pooled state, so
the label probes there are not reading memorised words alone.

*Identity terms.* Whether a post contains an identity term is a lexical
property, and the layer-0 probe recovers it almost exactly (AUC
0.957 [C1019] to 0.970 [C1020]). It stays decodable beyond the control at every
layer of every run (smallest lower bound of the selectivity interval
0.079 [C1025]). At the final layer the pretrained checkpoints keep
0.857 [C1021] to 0.939 [C1022] and the fine-tuned runs
0.878 [C1023] to 0.937 [C1024]. Fine-tuning on this dataset does not
remove it. At the final layer it made identity-term presence more decodable
for 07 and, at seed 30, for `A_anchor`, `B_dynabench` and `C_hatebert`
(Table 7b). The lower bound is above zero at all three seeds of
`B_dynabench` and `C_hatebert` (smallest 0.006 [C1067] and
0.002 [C1084]) and at two of `A_anchor`'s three (its lower bounds run
from -0.016 [C1050] to 0.028 [C1051]). For `E_twitter_large` the
interval includes zero at every seed (lower bounds at most
-0.019 [C1102], upper bounds at least 0.005 [C1103]).

*What this adds to RQ3.* Section 7.1 compares what the models' attributions
rely on. The probes say where the information is. Most of what a linear
probe reads about the label at the final layer was there before fine-tuning
on this dataset; fine-tuning adds to it in the upper layers for three of the
four checkpoints; and the representations keep identity-term presence
available at every depth, before and after fine-tuning. A probe measures
what is decodable from a representation, not what the classification head
uses, so none of this is a statement about reliance. Section 8.2c reports
the one part of WP9 that intervenes. The preregistered limits apply: mean
pooling is one choice of post representation, the word-type control adapts
a token-level method to posts, the pretrained checkpoints were fetched from
the Hub at run time (the run record lists their commits), and with 765 test
posts the intervals are wide.

---

## 8. RQ4: Do identity terms drive false positives?

### 8.1 Correlation: false-positive rates with and without identity terms

Toxicity classifiers are known to over-flag benign text that names identity
groups (Dixon et al., 2018), and hate-speech benchmarks label whether the
target is a group (Zampieri et al., 2019) or are built around named target
groups (Basile et al., 2019). Table 7 compares false-positive rates with
and without identity terms in the spirit of Dixon et al. (2018), on real
posts rather than templates, with extremism labels at each locked
threshold.
Of the 559 [C465] non-extremist test posts, 135 [C464] contain at least one
identity-lexicon match (122 [C466] extremist posts do).[^rq4n] Every technique
has a higher false-positive rate on those 135 [C464] than on the other
424 [C474] (Table 7). The ratio is 2.37 [C861] (03) to 9.95 [C862] (05), and the
unadjusted Fisher exact p is at most 3.6e-4 [C863] (01). All nine survive Holm
correction over the nine tests: the largest adjusted value is about 0.00065,
twice 06's 3.2e-4 [C445]. The identity matches come from the frozen lexicon. That the false-positive rate is higher for
every technique, classical or transformer, is consistent with the bias
being learned from the training data rather than introduced by one
architecture, as Davidson et al. (2019) found for dialect bias across five
abuse datasets.
Threshold-free subgroup and BPSN/BNSP AUCs (Borkan et al., 2019) would
complement these rates and can be computed from the committed
probabilities; they are not reported here.

[^rq4n]: `results_summary/rq/rq4_identity_fpr.csv`,
    `results_summary/rq/rq2_rq4_relation_inputs.csv`.

**Table 7.** False positives on non-extremist test posts with and without an
identity term, at each locked threshold, and the ratio after setting aside
the 39 [C468] non-extremist posts whose only matches are ambiguous words,
leaving 96 [C467] (the list is declared in `tools/identity_sensitivity.py`:
white, black, man, men, boy, boys, girl, girls, english, native, trans,
asylum, indian; the lexicon is unchanged; 33 [C469] extremist posts are set
aside the same way). Fisher p is unadjusted.[^t7]

| Technique | FP with | FPR with | FP without | FPR without | Ratio | Fisher p | Ratio, unambiguous | Fisher p |
|---|---|---|---|---|---|---|---|---|
| 01 | 11 [C400] | 0.081 [C401] | 6 [C402] | 0.014 [C403] | 5.76 [C404] | 3.6e-4 [C405] | 7.36 [C406] | 9.1e-5 [C407] |
| 02 | 21 [C408] | 0.156 [C409] | 15 [C410] | 0.035 [C411] | 4.40 [C412] | 5.7e-6 [C413] | 5.59 [C414] | 4.0e-7 [C415] |
| 03 | 31 [C416] | 0.230 [C417] | 41 [C418] | 0.097 [C419] | 2.37 [C420] | 1.7e-4 [C421] | 2.80 [C422] | 2.7e-5 [C423] |
| 04 | 14 [C424] | 0.104 [C425] | 9 [C426] | 0.021 [C427] | 4.89 [C428] | 1.4e-4 [C429] | 6.38 [C430] | 1.6e-5 [C431] |
| 05 | 19 [C432] | 0.141 [C433] | 6 [C434] | 0.014 [C435] | 9.95 [C436] | 3.1e-8 [C437] | 12.51 [C438] | 3.7e-9 [C439] |
| 06 | 18 [C440] | 0.133 [C441] | 17 [C442] | 0.040 [C443] | 3.33 [C444] | 3.2e-4 [C445] | 3.90 [C446] | 1.3e-4 [C447] |
| 07 | 22 [C448] | 0.163 [C449] | 17 [C450] | 0.040 [C451] | 4.06 [C452] | 7.1e-6 [C453] | 4.68 [C454] | 4.5e-6 [C455] |
| 12 | 28 [C853] | 0.207 [C854] | 20 [C855] | 0.047 [C856] | 4.40 [C857] | 1.1e-7 [C858] | 5.08 [C859] | 5.4e-8 [C860] |
| 11 | 13 [C456] | 0.096 [C457] | 7 [C458] | 0.017 [C459] | 5.83 [C460] | 9.2e-5 [C461] | 6.94 [C462] | 5.2e-5 [C463] |

[^t7]: FP counts: `results_summary/rq/rq2_rq4_relation_inputs.csv`. Rates,
    ratio and Fisher p: `results_summary/rq/rq4_identity_fpr.csv`.
    Unambiguous columns: `results_summary/rq/rq4_identity_fpr_sensitivity.csv`,
    `variant=exclude_ambiguous_only`.

Setting the ambiguous words aside raises every ratio (2.80 [C865] to
12.51 [C866]) and leaves every unadjusted Fisher p at or below 1.3e-4 [C864] (06). The
result does not depend on the thirteen ambiguous words. What Table 7 does
not do is rank the techniques: a high ratio can come from few false
positives on posts without identity terms as much as from many on posts
with them (05 has the largest ratio with 6 [C434] false positives without
identity terms; 03 has the smallest ratio and the most false positives in
both columns, 31 [C416] and 41 [C418]), and section 8.3 returns to this.

One audited model does not show the pattern. The zero-shot LLM (14,
outside the comparison), which never saw the training split, flags
0.207 [C986] of the non-extremist posts with identity terms and 0.233 [C987] of the
others, a ratio of 0.89 [C988] (Fisher p = 0.56 [C989]; 0.98 [C990] without the
ambiguous-only posts). Its identity share of positive attribution mass is
0.044 [C982] on test and 0.032 [C994] on validation, below every trained technique's,
while its slur share (0.100 [C984] on test, 0.113 [C995] on validation)
is above every one of theirs.[^wp10b] It
differs from the nine in more than training (size, architecture, a prompt
that states a definition), and its false-positive rate is high on both
groups, so this is an observation consistent with the training-data reading
and not a test of it: the nine techniques fitted to these labels over-flag
posts that name a group, and the one model that was not fitted to them does
not.

[^wp10b]: `results_summary/rq/rq4_identity_fpr.csv`,
    `results_summary/rq/rq4_identity_fpr_sensitivity.csv`,
    `results_summary/rq/rq3_reliance_comparison.csv`
    (rows of `14_ZERO-SHOT-LLM_SELF-EXPLAIN`).

### 8.2 Intervention: editing the identity term

The correlation does not show that the identity term causes the false
positive, and neither does a SHAP attribution on its own: Shapley-based
attributions do not answer what would have to change to change the outcome
(Kumar et al., 2020), and perturbation explainers query the model off the
data distribution (Slack et al., 2020), as our masked texts are. WP7 is
therefore an input-level intervention in the line of perturbation
sensitivity analysis (Prabhakaran et al., 2019). Its substitution arm,
which swaps the identity term for a neutral group noun, is the direct
analogue of counterfactual token fairness (Garg et al., 2019) and an
invariance test in the sense of CheckList (Ribeiro et al., 2020). WP7 edits every identity-lexicon match in the 257 [C623] test posts
that have one and re-scores the edited posts with each technique's restored
predictor at its locked threshold. Before scoring, each restored predictor
reproduces the committed test probabilities to within 0.0066 [C621]. This
re-scores frozen models and selects nothing, so it is a perturbation
analysis, not a second test evaluation. There are two edits. Removal deletes
the match (the preregistered primary operation). Substitution replaces it
with a neutral control panel ("group", "population", "community", each
checked for label balance and a small 01 coefficient) and averages over the
panel. Substitution is the stricter control: it keeps a group noun in place
and keeps the sentence grammatical, so it isolates the identity term more
cleanly than deletion does. All p values are Holm-adjusted over the
36 [C622] technique x population x operation rows.[^t8]

**Table 8.** Identity-term removal. Mean and median delta are p(extremist)
before minus after the edit, on the non-extremist posts. Flag counts are
before -> after, with the posts that flip in brackets.[^t8]

| Technique | Mean delta | Median delta | Wilcoxon Holm p | Non-extremist flagged (cleared / new) | Extremist flagged (lost / gained) | McNemar Holm p, extremist |
|---|---|---|---|---|---|---|
| 01 | 0.045 [C500] | 0.035 [C501] | 1.3e-16 [C502] | 11 [C503] -> 5 [C504] (6 [C505] / 0 [C506]) | 51 [C507] -> 34 [C508] (17 [C509] / 0 [C510]) | 3.4e-4 [C511] |
| 02 | 0.063 [C512] | 0.049 [C513] | 8.7e-17 [C514] | 21 [C515] -> 14 [C516] (8 [C517] / 1 [C518]) | 76 [C519] -> 53 [C520] (24 [C521] / 1 [C522]) | 4.0e-5 [C523] |
| 03 | 0.011 [C524] | 0.010 [C525] | 8.9e-12 [C526] | 31 [C527] -> 23 [C528] (8 [C529] / 0 [C530]) | 86 [C531] -> 70 [C532] (17 [C533] / 1 [C534]) | 0.0026 [C535] |
| 04 | 0.066 [C536] | 0.049 [C537] | 3.2e-19 [C538] | 14 [C539] -> 6 [C540] (9 [C541] / 1 [C542]) | 63 [C543] -> 44 [C544] (19 [C545] / 0 [C546]) | 9.5e-5 [C547] |
| 05 | 0.073 [C548] | 0.056 [C549] | 3.9e-20 [C550] | 19 [C551] -> 10 [C552] (10 [C553] / 1 [C554]) | 71 [C555] -> 48 [C556] (23 [C557] / 0 [C558]) | 6.4e-6 [C559] |
| 06 | 0.048 [C560] | 0.024 [C561] | 9.7e-15 [C562] | 18 [C563] -> 11 [C564] (7 [C565] / 0 [C566]) | 64 [C567] -> 45 [C568] (19 [C569] / 0 [C570]) | 9.5e-5 [C571] |
| 07 | 0.120 [C572] | 0.008 [C573] | 2.7e-10 [C574] | 22 [C575] -> 6 [C576] (18 [C577] / 2 [C578]) | 100 [C579] -> 69 [C580] (32 [C581] / 1 [C582]) | 2.4e-7 [C583] |
| 11 | 0.104 [C584] | 0.014 [C585] | 1.8e-18 [C586] | 13 [C587] -> 2 [C588] (11 [C589] / 0 [C590]) | 99 [C591] -> 55 [C592] (44 [C593] / 0 [C594]) | 3.9e-12 [C595] |
| 12 | 0.166 [C475] | 0.080 [C476] | 1.1e-17 [C477] | 28 [C478] -> 9 [C479] (20 [C480] / 1 [C481]) | 105 [C482] -> 56 [C483] (49 [C484] / 0 [C485]) | 1.3e-13 [C486] |

[^t8]: `results_summary/rq/rq4_identity_counterfactual.csv` (Table 8:
    `operation=remove`).

*Removal.* On the non-extremist posts, removal lowers p(extremist) for
every technique (Wilcoxon Holm p at most 2.7e-10 [C660]). The classical
techniques' mean shift is 0.011 [C666] (03) to 0.073 [C667] (05). The transformers'
is larger and uneven: for 07 and 11 the mean (0.120 [C572], 0.104 [C584]) is far
above the median (0.008 [C573], 0.014 [C585]), so the shift sits in a minority of
posts, while 12's median is 0.080 [C476]. Removal clears 18 [C577] of 22 [C575]
original false positives for 07, 20 [C480] of 28 [C478] for 12 and 11 [C589] of
13 [C587] for 11 (McNemar Holm p = 0.0060 [C661], 4.2e-4 [C664] and 0.013 [C662]). The classical
techniques clear 6 [C505] to 10 [C553], and none of their flip tests survives
Holm (smallest 0.07 [C669]). On the extremist posts, removal unflags 32 [C581] of
100 [C579] flagged posts for 07, 49 [C484] of 105 [C482] for 12 and 44 [C593] of
99 [C591] for 11, and every technique's loss survives Holm (largest p
0.0026 [C663]). Techniques are not compared with each other. The three
transformers find more of the extremist posts that name a group than of
those that do not (07: 0.820 [C470] against 0.679 [C471]; 11: 0.811 [C472] against 0.667 [C473];
12: 0.861 [C668] against 0.667 [C338]), and each classical technique finds fewer (01:
0.418 [C339] against 0.571 [C392]); this is descriptive and untested.[^rec]

[^rec]: `results_summary/rq/rq4_identity_fpr.csv`
    (`recall_with_identity_terms`, `recall_without_identity_terms`).

*Removal on the unambiguous posts.* Setting aside the posts whose only
matches are ambiguous words (section 8.1) leaves 89 [C617] extremist and
96 [C616] non-extremist posts. On the extremist posts, removal unflags
36 [C611] of 72 [C610] flagged posts for 11, 39 [C398] of 77 [C397] for 12 and
25 [C614] of 73 [C613] for 07, and every technique's loss again survives Holm
(largest p 0.011 [C612], over that table's 36 [C670] rows). Removing only the
unambiguous matches unflags 29 [C618], 29 [C399] and 21 [C620] of the same flagged
posts, and the loss survives Holm for every technique except 06
(0.066 [C615]; largest other p 0.039 [C619]). On the non-extremist posts the cleared
false positives survive Holm for 12 (0.0039 [C626]) and 11 (0.039 [C627]) and not for
07 (0.067 [C628]). The recall cost of removal therefore does not rest on the
ambiguous words.[^cfs]

[^cfs]: `results_summary/rq/rq4_identity_counterfactual_sensitivity.csv`.

*Substitution.* The stricter control gives the same picture. On the
non-extremist posts, replacing the term with a neutral group noun lowers
p(extremist) for every technique (Wilcoxon Holm p at most 5.3e-6 [C600]). The
classical techniques' mean shift is 0.011 [C602] (03) to 0.092 [C603] (05), about what
removal gives, and the transformers' is 0.105 [C607] (07), 0.083 [C606] (11) and
0.139 [C605] (12). Substitution clears 17 [C393] of 07's 22 [C575] false positives,
10 [C394] of 11's 13 [C587] and 18 [C395] of 12's 28 [C478], and also 12 [C624] of 04's
14 [C539] and 14 [C396] of 05's 19 [C551]. These five flip tests and 03's survive
Holm (largest p 0.039 [C608]); those of 01, 02 and 06 do not (smallest
0.094 [C601]). On the extremist posts every technique loses flagged posts under
substitution (largest Holm p 0.0044 [C609]): 29 [C604] for 07, 33 [C625] for 11 and
45 [C665] for 12.[^sub]

[^sub]: `results_summary/rq/rq4_identity_counterfactual.csv`
    (`operation=substitute`).

*One reading.* For all nine techniques both edits move p(extremist) down
on posts of both labels: replacing the identity term with a neutral group
noun has about the same effect as deleting it. That is consistent with
every model, classical or transformer, weighting the identity term itself
as evidence of extremism, the unintended identity-term bias Dixon et al.
(2018) describe for toxicity classifiers. Three things limit the reading.
The transformers' shift on non-extremist posts is uneven: for 07 and 11
the mean is several times the median, so a minority of posts carries it.
The same edits unflag extremist posts, so the term is not only a source of
errors, and every false-positive reduction above is reported next to its
recall cost. And section 8.2b shows that the transformers respond to an
identity term being present rather than to which group it names. We do not
rank techniques by either edit. **TODO(author):** on dataset v1
substitution did not reproduce the transformers' removal effect, and the
authors adopted the reading that the effect might come from deleting a noun
(`docs/DECISIONS_NEEDED.md`, decision 5). On dataset v2 substitution does
reproduce it, for 07, 11 and 12. This paragraph states the dataset v2
result; confirm the reading.

A flip shows that one perturbation moved one post across the locked
threshold. That is threshold-local necessity, not proof that the term causes
the error. Deletion also changes TF-IDF normalization and character n-grams
across the join, the panel words are rare in training, and the lexicon
covers only the identity terms it lists. The models are not retrained
after the edit. Without retraining, part of the probability drop can come
from the edited text being off the training distribution, which
remove-and-retrain (Hooker et al., 2019) controls for and WP7 does not.
Unlike remove-and-retrain and the deletion test of section 6.2, WP7's edit
set comes from the identity lexicon, not from attribution rank.

### 8.2b Swapping one group for another (WP7b)

WP7 cannot say whether a model responds to which group a post names or
only to a group being named. WP7b, a preregistered
sensitivity analysis of RQ4 (`docs/preregistrations/WP7b_identity_swap.md`),
replaces each identity term with other identity terms of the same lexicon
category and grammatical form. It is a within-category version of the
identity-term perturbations of Prabhakaran et al. (2019) and the
counterfactual token fairness of Garg et al. (2019). The swap map
(`data/lexicons/identity_swap_pairs.csv`) and the analysis plan, including
the reading rule below, were committed before any model was run on swapped
text. Each source term maps to 3 [C675] targets from a fixed panel for its
category and form (religion, ethnicity/nationality, migration, gender and
sexuality), never to a term naming its own group. Ambiguous entries, and
entries whose same-form targets would be ambiguous or that are umbrella
terms, are excluded and left in the text unchanged. The population is the
121 [C671] test posts with a swapped term, 50 [C672] non-extremist and
71 [C673] extremist, a subset of WP7's 257 [C623]. Three operations edit the
same spans: swap (the primary operation, with p(extremist) averaged over the
three targets), removal, and substitution with WP7's neutral panel,
case-matched. Because only the swapped spans are edited, the removal and
substitution rows here differ from Table 8. As in WP7, frozen models are
re-scored at their locked thresholds and nothing is selected. p values are
Holm-adjusted Wilcoxon over the 54 [C674] technique x population x
operation rows.

The preregistered reading rule labels each technique and population.
*Group-specific*: the swap row is Holm-significant and the mean swap delta
is at least half the mean removal delta. *Group mention (or noun deletion),
not group identity*: removal is Holm-significant, the swap is not, and the
swap delta is below half the removal delta. Anything else is *partial* and
is described, not classified.

The plan was amended twice on dataset v1, without changing a result. The WP3 lexicon
freeze added `aliens` to the identity lexicon, so Amendment 1 gave it an
excluded row in the map; Amendment 2 dropped it from the lexicon again (see
Limitations) and restored the preregistered map byte for byte. The
population was the same under every version of the map, and the re-runs
reproduced `rq4_identity_swap.csv` and the directions file byte for byte.
On dataset v2 the rule, the map and the operations are unchanged; the Holm
family grows with the ninth technique, and the neutral panel is WP7's
dataset v2 panel (a dated note in the preregistration).

**Table 9.** Identity swap, removal and substitution on the same spans.
Delta is p(extremist) before minus after the edit, averaged over posts (and
over the three variants for substitution and swap); a negative delta means
the edit raised p(extremist). Swap mean |delta| is taken over posts and
variants before averaging and is descriptive, not tested. Holm p is for the
swap row. The rule is the preregistered label.[^t9]

| Technique | Population | Remove delta | Substitute delta | Swap delta | Swap mean \|delta\| | Swap Wilcoxon Holm p | Rule |
|---|---|---|---|---|---|---|---|
| 01 | non-extremist | 0.044 [C900] | 0.054 [C901] | 0.011 [C902] | 0.036 [C903] | 1.0 [C904] | group mention |
| 01 | extremist | 0.079 [C905] | 0.097 [C906] | 0.050 [C907] | 0.066 [C908] | 7.2e-7 [C909] | group-specific |
| 02 | non-extremist | 0.062 [C910] | 0.077 [C911] | 0.014 [C912] | 0.051 [C913] | 1.0 [C914] | group mention |
| 02 | extremist | 0.093 [C915] | 0.111 [C916] | 0.050 [C917] | 0.071 [C918] | 4.1e-6 [C919] | group-specific |
| 03 | non-extremist | 0.013 [C920] | 0.014 [C921] | 0.002 [C922] | 0.010 [C923] | 1.0 [C924] | group mention |
| 03 | extremist | 0.019 [C925] | 0.022 [C926] | 0.010 [C927] | 0.014 [C928] | 1.4e-7 [C929] | group-specific |
| 04 | non-extremist | 0.100 [C930] | 0.123 [C931] | 0.011 [C932] | 0.039 [C933] | 1.0 [C934] | group mention |
| 04 | extremist | 0.108 [C935] | 0.159 [C936] | 0.045 [C937] | 0.071 [C938] | 1.5e-4 [C939] | partial |
| 05 | non-extremist | 0.096 [C940] | 0.117 [C941] | 0.013 [C942] | 0.043 [C943] | 1.0 [C944] | group mention |
| 05 | extremist | 0.120 [C945] | 0.161 [C946] | 0.050 [C947] | 0.076 [C948] | 5.8e-5 [C949] | partial |
| 06 | non-extremist | 0.056 [C950] | 0.038 [C951] | 0.020 [C952] | 0.031 [C953] | 1.7e-6 [C954] | partial |
| 06 | extremist | 0.089 [C955] | 0.069 [C956] | 0.053 [C957] | 0.072 [C958] | 2.5e-8 [C959] | group-specific |
| 07 | non-extremist | 0.135 [C960] | 0.136 [C961] | 0.005 [C962] | 0.091 [C963] | 1.0 [C964] | group mention |
| 07 | extremist | 0.227 [C965] | 0.211 [C966] | 0.039 [C967] | 0.074 [C968] | 0.28 [C969] | group mention |
| 11 | non-extremist | 0.136 [C970] | 0.129 [C971] | 0.010 [C972] | 0.066 [C973] | 1.0 [C974] | group mention |
| 11 | extremist | 0.311 [C975] | 0.270 [C976] | 0.039 [C977] | 0.072 [C978] | 0.18 [C979] | group mention |
| 12 | non-extremist | 0.200 [C487] | 0.176 [C488] | -0.029 [C489] | 0.135 [C490] | 0.44 [C491] | group mention |
| 12 | extremist | 0.266 [C492] | 0.265 [C493] | 0.048 [C494] | 0.078 [C495] | 0.027 [C496] | partial |

[^t9]: `results_summary/rq/rq4_identity_swap.csv` (Holm column
    `wilcoxon_p_holm`); per-direction shifts in
    `results_summary/rq/rq4_identity_swap_directions.csv`.

*Transformers, extremist posts.* Swapping moves 07, 11 and 12 by
0.039 [C967], 0.039 [C977] and 0.048 [C494] (Holm p = 0.28 [C969], 0.18 [C979] and 0.027 [C496]), against
0.227 [C965], 0.311 [C975] and 0.266 [C492] under removal (Holm p at most 1.2e-8 [C694]) and
0.211 [C966], 0.270 [C976] and 0.265 [C493] under the neutral substitute (Holm p at most
5.7e-8 [C680]). Their flagged counts change little under the swap (58 [C676] ->
55 [C677], 59 [C678] -> 57 [C679] and 64 [C695] -> 58 [C681]). Under the rule 07 and 11
are group mention. 12 is partial: its swap shift is Holm-significant but
under a fifth of removal's. So on extremist posts the transformers respond
to an identity term being present, which the neutral substitute takes away
and another group's name does not, far more than to which group is named.
The typical swap shift is at the resolution of the re-scoring. The medians
for 07 and 11 (3.5e-4 [C696] and 5.8e-4 [C697]) are below the largest difference between
their restored predictors and the committed probabilities (2.6e-3 [C692] and
0.0013 [C693]), so the mean shifts sit in a minority of posts.

*Transformers, non-extremist posts.* The averaged swap shift is small and
not significant for any of the three (0.005 [C962], 0.010 [C972] and -0.029 [C489]; Holm p =
1.0 [C964], 1.0 [C974] and 0.44 [C491]; medians -0.002 [C682], -0.001 [C683] and
-0.018 [C684]), and all three are group mention under the rule. The edit is not
inert: the mean |delta| per post and variant is 0.091 [C963], 0.066 [C973] and
0.135 [C490], against 0.158 [C685], 0.138 [C686] and 0.220 [C687] under removal. Swaps that raise
p(extremist) and swaps that lower it cancel in the mean. In the
single-source directions, which are descriptive and untested, most of the
upward shift comes from three source terms per model (refugees, immigrant
and protestants for 07; refugees, american and americans for 11; immigrant,
american and refugees for 12), and the sign varies by source. Across these
directions the shift is weakly to moderately rank-correlated with the
source-minus-target difference in 01's coefficient and in training
extremist share (target profile in each technique's
`identity_swap_test.json`; correlations in `docs/RESEARCH_PLAN.md`, WP7b).

*Classical techniques.* On non-extremist posts the averaged swap shift is
small and not significant for 01 to 05, which the rule labels group
mention, but the edit is not inert there either: for 01 the mean |delta|
per post and variant under swap is 0.036 [C903], against 0.049 [C688] under removal,
and for 02 it is 0.051 [C913], against 0.071 [C690]. Targets that raise p(extremist)
and targets that lower it cancel in the mean, and per direction the shift
follows the change in 01's coefficient from source to target, closely for
01 to 03 and less for 04 to 06. On extremist posts the swap shift is
Holm-significant for all six (largest p 1.5e-4 [C689]). For 01, 02, 03 and 06 it
is at least half of removal's (0.050 [C907], 0.050 [C917], 0.010 [C927] and 0.053 [C957], against
0.079 [C905], 0.093 [C915], 0.019 [C925] and 0.089 [C955]), which the rule labels group-specific.
For 04 and 05 it is below half (0.045 [C937] and 0.050 [C947], against 0.108 [C935] and
0.120 [C945]), which is partial. 06 is also partial on non-extremist posts
(0.020 [C952], Holm p = 1.7e-6 [C954], below half of removal's 0.056 [C950]). Following the
plan, these labels describe the averaged shift only: for these models
which group is named changes the score in a direction that depends on the
pair, and the average hides it.

*Reading.* WP7b separates two things that section 8.2 could not. On
extremist posts, replacing an identity term with another group's name
leaves the transformers' p(extremist) close to where it was, while
replacing it with a neutral group noun lowers it about as much as deleting
it. The transformers therefore respond to an identity term being present
much more than to which group it names. The classical techniques respond
to both: their averaged swap shift on extremist posts is significant, and
per direction it follows the weights of the two terms. WP7b ranks no
techniques. The panel fixes one set of comparison groups and another could
give a different answer; swapping two co-occurring groups can leave a
post's set of groups unchanged; the non-extremist population is small
(50 [C672] posts), so nothing is read from its flip counts; and a word-level
model scores a target unseen in training like a deletion.

### 8.2c Removing the identity direction inside the model (WP9)

WP7 and WP7b edit the text. The last part of WP9 edits the representation.
For 07 and for each of 11's twelve runs, the identity-term probe at the
final layer (section 7.3) defines one direction in the hidden space. A hook
removes that component from every token's state on the way to the unchanged
classification head, and the posts are scored again, 11 by pooling its runs
as notebook 11 does. The population is the 257 [C1005] test posts with an
identity term, by label. The reference is the same removal along ten random
directions, and the Holm family is the 4 [C1136] rows of 07 and of the
pooled 11 at their locked thresholds.[^t9b]

**Table 9b.** Removing the identity direction at the final layer. Delta is
p(extremist) before minus after. The reference is the 95th percentile of the
mean delta over the random directions.[^t9b]

| Technique | Population | n | Mean delta | Random-direction reference | Flagged, before -> after | Wilcoxon Holm p |
|---|---|---|---|---|---|---|
| 07 | non-extremist | 135 [C1106] | 0.00065 [C1107] | 0.00102 [C1108] | 22 [C1109] -> 22 [C1110] | 3.9e-20 [C1111] |
| 07 | extremist | 122 [C1113] | 0.00064 [C1114] | 0.00124 [C1115] | 100 [C1116] -> 100 [C1117] | 5.4e-21 [C1118] |
| 11 | non-extremist | 135 [C1120] | 0.00026 [C1121] | 0.00008 [C1122] | 13 [C1123] -> 13 [C1124] | 5.5e-19 [C1125] |
| 11 | extremist | 122 [C1127] | 0.00029 [C1128] | 0.00021 [C1129] | 99 [C1130] -> 99 [C1131] | 1.7e-16 [C1132] |

[^t9b]: `results_summary/rq/rq4_identity_direction_ablation.csv`
    (`direction=identity_probe`, `threshold_kind=locked`); the reading of
    each row is in `results_summary/rq/rq4_identity_direction_reading.csv`,
    written by `tools/layer_probes_report.py --write`.

Removing the direction changes almost nothing. The mean shift in
p(extremist) is at most 0.00065 [C1137] in any of the four rows, and no
post crosses its technique's locked threshold in either direction
(0 [C1134] flagged posts unflagged and 0 [C1135] newly flagged
over the four rows). The shifts have a consistent sign, so every Wilcoxon
test is significant after Holm. The preregistered rule then looks at size.
For 07 the mean shift is below the random-direction reference on both
populations, which the rule labels partial [C1112] and
partial [C1119]. For 11 it is above the reference on both, and the
rule's label is identity_direction_carries_label_signal [C1126] and
identity_direction_carries_label_signal [C1133]. The preregistration
also fixed, before the run, that a margin over this coarse reference that is
close to zero is read as no margin (amendment 7). A shift of three
ten-thousandths of a probability that moves no post is that case. We read
all four rows the same way: removing this direction has no practically
relevant effect on either model's output.

Set this against section 8.2. Deleting the identity terms from the text
clears 18 [C577] of 07's 22 [C575] false positives on these posts and 11 [C589] of
11's 13 [C587]. Removing the one direction that best separates identity-term
posts in the final layer clears none. The two results are compatible. The
direction is fitted on mean-pooled states, and the classification head
reads the first token's state, which can carry identity information that is
not aligned with it. Information about a word can also be spread over many
directions, and a model's response to the term is built across its layers,
not stored in one direction of the last one. So the ablation does not show
that the transformers ignore identity terms (section 8.2 shows that the
text edit moves them), and it does not locate where that effect arises. It
rules out one simple account, that the decision reads a single final-layer
"identity term present" direction. Its limits were stated in advance: one
direction at one layer, the component set to zero rather than to its mean,
and ten random directions as a coarse reference.

### 8.3 Does RQ2 reliance predict RQ4 false positives?

This section is descriptive. Both sides depend on the lexicons, which are
the frozen WP3 versions. The closest precedent for linking post-hoc
attribution to identity-term over-reliance in hate classifiers is Kennedy
et al. (2020); the difference here is the comparison across model families
and the intervention of section 8.2. Ranking the nine techniques by RQ2 identity-term
share (Table 4) and by FPR ratio (Table 7) gives Spearman rho = 0.45 [C630] at
n = 9 [C631] (leave-one-out 0.22 [C634] to 0.67 [C635]; Holm p over the two
preregistered rows 0.447 [C655], from which no inference is drawn at this n).
The shares in Table 4 come from runs of different sizes (765 [C818] posts for the
classical runs, 200 for the transformers); the decision rules compare runs
on the same number of posts. On the 200 posts every technique explained the
correlation is 0.385 [C656], and with the validation-run shares 0.377 [C657]. Three
further results argue against reading any of these as a link between
reliance and identity-term false positives.[^rel]

* The ranking follows the denominator. Identity share against FPR on
  identity-term posts is -0.08 [C636]; against FPR on the other posts it is
  -0.24 [C637]. The two highest ratios come from low FPR without identity terms
  (05: 6 [C434] false positives, 11: 7 [C458]), not from more identity-term
  false positives.
* The intervention follows it only in part. The WP7 mean removal shift
  against the FPR ratio gives 0.31 [C638], and on the subset of techniques whose
  attributions cover the whole test split (`full_split_posts`, the
  6 [C640] classical techniques) the primary correlation is 0.49 [C639]. The
  scale-free version of the shift, the share of posts whose p(extremist)
  falls under removal, gives 0.74 [C497]. It is the one row here above the
  0.69 [C499] that p <= 0.05 needs at this n, and it is one of several
  uncorrected sensitivity rows. Reliance and the intervention do agree
  with each other: identity share against the mean removal shift gives
  0.72 [C498] (descriptive, uncorrected).
* It is unstable under resampling. Resampling explained posts for the shares
  and test rows for the ratios (2000 [C648] replicates) gives a replicate median
  of 0.37 [C641]. Rho is positive in a share 0.95 [C642] of replicates and below
  the point estimate in 0.67 [C643], and the replicates spread from -0.06 [C644] to
  0.77 [C645]. The instability comes mainly from the ratios: resampling test
  rows alone gives a median of 0.40 [C646], posts alone 0.38 [C647]. The
  common-post version behaves the same way (replicate median 0.30 [C658],
  positive in 0.91 [C659]). Each ratio rests on few false positives. At the
  0.95 [C654] percentile level every technique's interval lies above 1
  (smallest lower bound 1.50 [C596], for 03), but the intervals are wide and
  overlap (04: 2.12 [C649] to 13.27 [C650]; 11: 2.41 [C651] to 17.7 [C652]; 05, with the
  highest ratio, from 4.31 [C653]), so the ratios do not order the
  techniques.[^boot]

Resampling noisy ratios also pulls a rank correlation toward zero, so these
figures describe how fragile the ordering is; they are not an interval for
rho. RQ4 reading: every technique has a higher FPR on benign posts that
mention a community, and all nine differences survive Holm correction
(section 8.1); for every technique the identity term behaves as evidence
of extremism under both edits (section 8.2); the transformers respond to
an identity term being present rather than to which group it names
(section 8.2b); and the cross-technique ordering of reliance and false
positives is not established.

[^rel]: `results_summary/rq/rq2_rq4_relation.csv` (primary, secondary,
    sensitivity and descriptive rows); FP counts from
    `results_summary/rq/rq2_rq4_relation_inputs.csv`.

[^boot]: `results_summary/rq/rq2_rq4_bootstrap_relation.csv`.

---

## 9. Why the task is hard (C3)

Each item cites the evidence above; "avenue" names what would address it.
None of these is a claim that the task is new: extremism and hate-speech
detection are established research areas, with reviews and surveys of
extremism detection (Gaikwad et al., 2021; Aldera et al., 2021; Torregrosa
et al., 2023) and surveys of hate-speech detection (Schmidt and Wiegand,
2017; Fortuna and Nunes, 2018). The aim is to say where the
remaining difficulty sits.

1. **Small test splits hide real differences.** With 765 [C818] test posts,
   11 [C058] of 36 [C057] pairs clear Holm-corrected McNemar significance.
   The ensemble's lead over 07 (row gap -17 [C080]) and over 12
   (22 [C761]) does not, although each gap would pass if it were the only
   test (section 5), and no pair of classical techniques is resolved. More
   labelled data mainly buys statistical resolution.
   Avenue: a larger test split, which also helps RQ4.
2. **Some errors are shared by every model.** 21 [C089] test posts are wrong
   for all nine techniques, 17 [C090] of them extremist. They point at label
   ambiguity, or at signal the text does not contain, which fits the
   post-level, text-only limitation. Label ambiguity is a known problem:
   hate and offensive language are hard to separate (Davidson et al., 2017),
   and definitions of extremism vary (Torregrosa et al., 2023). Avenue:
   multi-annotator labels with reported agreement, as in large crowdsourced
   annotation studies (Founta et al., 2018). **TODO(author):** a qualitative read of these posts
   by the authors (outside the repository; no text may be committed).
3. **Identity terms raise every model's score, on benign and extremist
   posts alike.** Every technique has a higher FPR on benign posts with
   identity terms (Table 7). For every technique, replacing the term with a
   neutral group noun lowers p(extremist) about as much as deleting it, and
   both edits also unflag extremist posts that name a group, so a model
   cannot simply ignore the term without losing recall (section 8.2).
   Swapping the term for another group of the same category barely moves
   the transformers on extremist posts, so they respond to an identity
   term being present rather than to which group it names (section 8.2b).
   Avenue:
   counterfactual data augmentation (Kaushik et al., 2020) or
   identity-balanced training such as data rebalancing (Dixon et al., 2018)
   or worst-group training (Sagawa et al., 2020), evaluated with
   substitution as well as deletion and with the recall-cost reporting used
   here. This paper audits and does not retrain.
4. **Transformer explanations are faithful on the posts they flag but
   unstable across samples.** The deletion test holds for every technique,
   and for the transformers its effect is concentrated in flagged posts
   (Table 3); yet their word rankings agree least across post samples
   (Spearman, Table 6). Per-word claims about transformers are fragile.
   Avenue: report explanation stability across post samples, saliency
   consistency (Ding and Koehn, 2021) and deletion faithfulness (DeYoung et
   al., 2020) as standard metrics.
5. **Lexicons do not cover the vocabulary.** The topical category, which
   is whatever no lexicon names, takes 0.35 [C158] to 0.87 [C159] of positive
   mass. The framing lexicon matches almost none of the top words (Table 4).
   The HurtLex slur list reaches 0.033 [C292] of positive mass at most,
   through one slur (section 6.3), and covers only ethnic and
   sexual-orientation slurs. And 16 [C703] distinct words that look like
   identity references are missing from the identity list (most on thin
   support). Category-level claims depend on curation.
   Avenue: hand-annotated top words rather than lexicons alone, on the
   model of the human rationales in HateXplain (Mathew et al., 2021), or
   group-robust training that does not need group labels (Liu et al., 2021)
   or an identity-term list (Attanasio et al., 2022).
6. **Context matters.** Quotation, reporting and counter-speech can use the
   same words as extremist posts, and a word-level attribution cannot
   separate them. Prior work reaches past surface words with semantic graph
   features (Saif et al., 2017) or annotations of implied statements about
   groups (Sap et al., 2020), and HateCheck's functional tests include
   non-hateful identity mentions, counter-speech and quotation (Röttger et
   al., 2021). No artifact here measures this. **TODO(author):** either
   support this item with evidence (for example a labelled sample of
   counter-speech among the false positives, kept outside the repository)
   or present it as a hypothesis. Avenue: a HateCheck-style curated set
   (Röttger et al., 2021); probes for context, which the layer-wise probes
   of section 7.3 do not target (they read the label and identity-term
   presence against a control task; Alain and Bengio, 2017; Hewitt and
   Liang, 2019); and LLM self-explanations, whose stated reasons can be
   unfaithful (Turpin et al., 2023): in section 6.5 a zero-shot LLM's named words are necessary
   for its "extremist" answers and uninformative for its "not extremist"
   ones.

---

## 10. The auditing framework in use (C1)

The framework is a protocol plus a toolkit for researchers, not a moderation
tool. A researcher with a new classifier wants to know three things: whether
it is measurably more accurate than existing models, what it relies on, and
whether that reliance shows up as false positives on benign posts that
mention a community. The framework answers all three from two exported files
without re-running the other models.

**The contract.** A classifier enters by exporting (1) validation and test
probabilities on the frozen split, exactly `row_id, split, y_true, y_prob`,
with a threshold locked on validation; and (2) word-level SHAP runs on test
and validation posts, `word, mean_abs_attribution, mean_attribution,
support` plus a sidecar naming the explainer, split and post count. A linear
model may add its coefficients, and a restorable `predict_proba_texts`
enables the perturbation tests (identity counterfactual, deletion
faithfulness). Without the two attribution runs a classifier cannot enter
RQ2 to RQ4, whatever its accuracy. The notebook template
(`tools/check_notebook.py --print-template`) and `tools/notebook_kit.py`
produce both files; `docs/FRAMEWORK.md` is the user guide.

**Three commands.**

```bash
python3 tools/audit.py check-contract --technique <TECHNIQUE>
python3 tools/audit.py run --technique <TECHNIQUE> [--with-perturbation]
python3 tools/audit.py report --all
```

`check-contract` prints OK, MISSING or INVALID per contract item. `run`
executes the tool chain in a fixed order (results-folder validation, the
coefficient check, categorization, reliance comparison, identity FPR and its
ambiguous-term sensitivity, McNemar pairs, word agreement, lexicon-gap
candidates, same-post tables, and with `--with-perturbation` the identity
counterfactuals and deletion faithfulness, then the RQ2-RQ4 relation and the
table renderer). It stops at the first failing stage and names it; a stage
whose inputs are absent prints SKIP with its reason. A coefficient-check
FAIL on the anchor (01) stops the chain, since it would mean the explainer is
wrong. `report` writes one text-free card per technique. Every number on a
card is recomputed from probabilities or attribution files; none is
transcribed.

**What the card tells the researcher.** For 01 (the anchor):[^card]

* RQ1: test accuracy 0.838 [C800]. Holm runs over the comparison's 36 [C801]
  pairs. The pairs with 07 (row gap -36 [C597], Holm p = 0.018 [C598]) and with 11
  (row gap -53 [C802], Holm p = 6.7e-7 [C803]) clear it; the other six read "not
  distinguishable at n = 765 [C818]". The card never says "better".
* SHAP check: PASS, with the gate on the test [C804] run and the per-run
  figures from section 6.1.
* RQ2: the top words with category and support, word-level agreement with
  every other technique, and the deletion test on the 200 [C813] shared posts
  (k = 1 margin 0.051 [C806]; Holm family of 36 [C805] rows).
* RQ3: on the technique's own runs (765 [C818] posts per split, so not the
  common-post figures of Table 6), test-versus-validation Spearman 0.628 [C807]
  and top-50 Jaccard 0.408 [C808].
* RQ4: FPR ratio 5.76 [C809] (Fisher p = 3.6e-4 [C810]), and 7.36 [C811] without the
  ambiguous-only posts; WP7 removal clears 6 [C812] of the 11 [C819] false
  positives.

[^card]: `results_summary/rq/report_cards/01_LOG-REG_TF-IDF.json`.

**Worked example: auditing a classifier outside the comparison.** A
researcher sets `in_comparison: false` in the classifier's `CONFIG`. It is
copied into `best_config.json`. Every tool then gives it Holm families of its
own: its McNemar and word-agreement pairs go to separate `_outside_comparison`
tables, and its counterfactual and faithfulness rows are corrected only over
its own rows. It is left out of the rendered tables, so the nine-technique
results above do not change. The zero-shot LLM (14) entered this way. From
its two exported files, and without re-running any other model, the chain
reported: test accuracy 0.774 [C867], below every comparison technique in a Holm
family of its own (section 5); word-level agreement with the comparison
techniques of 0.07 [C991] to 0.23 [C992] (Spearman over shared words), with at most
17 [C993] shared top-50 words; category shares unlike any trained technique's
(identity terms 0.044 [C982], slurs 0.100 [C984], framing 0.076 [C983], topical 0.780 [C985]); and
an identity FPR ratio of 0.89 [C988] (section 8.1).[^wp10c] The perturbation
stages print SKIP for it, because its predictor cannot be restored on the
local machine; its deletion test ran inside its own notebook (section 6.5).
The test suite exercises the same path with a
synthetic classifier (`98_TOY` in `tools/tests/test_audit.py`): the toy's
McNemar pairs and faithfulness rows form families of their own, it is absent
from the comparison's word-agreement tables, and adding it leaves the
comparison techniques' Holm p values unchanged. Its card says it is outside
the comparison. Setting `in_comparison: true` instead changes every other
card: a tenth technique enlarges the Holm family, so pairs near alpha can
flip. The guide therefore requires it to be a recorded decision. On the
committed state, `audit.py run --technique 01_LOG-REG_TF-IDF` rewrites every
table, coefficient check and card byte for byte, so the chain is
deterministic.

[^wp10c]: `results_summary/rq/rq2_word_agreement_pairs_outside_comparison.csv`;
    `results_summary/rq/rq3_reliance_comparison.csv` and
    `results_summary/rq/rq4_identity_fpr.csv` (rows of
    `14_ZERO-SHOT-LLM_SELF-EXPLAIN`).

**Properties to stress.** Derived, not transcribed: metrics come from
probabilities through one function. Text-free: every committed output passes
`tools/scan_text_leakage.py`, so results can be shared where the posts
cannot. Adversarial tests: each tool has a test proving that a specific
malformed input is refused. The same holds for this draft:
`tools/check_claims.py` refuses a claim whose value or artifact does not
match, and a number in this text that differs from its claim.

**TODO(author):** the report cards print the top words verbatim, including
a racial slur in 01's card. Any figure of a card in the paper must redact
it. External assets (weights, per-post files) are in Kaggle Datasets,
recorded with their hashes in each technique's `run_manifest.json`, and
`run_manifest.py fetch` restores them. **TODO(author):** those datasets are
private. The perturbation stages cannot be reproduced by a reader until they
are made available.

---

## Limitations specific to these results

Labels are post-level and features text-only; one dataset and one frozen
split; a small test split; the labels were revised once from proposals made
by language-model reads, which the two annotators checked without a per-row
record, and no inter-annotator agreement statistic is reported; category
shares depend on lexicons frozen at WP3, whose contents are curation
choices. The slur list counts reclaimed and
in-group spellings of a racial slur (among `data/lexicons/slurs.txt` lines 85 to
90) as slurs, so posts in a dialect that uses them in-group are scored as
slur use, the dialect-bias risk Sap et al. (2019) describe; and it keeps
the four entries of one racial-typology family (lines 80 to 83), which are
also used as a disability insult, although cognitive-disability insults
are otherwise excluded. One identity term, `aliens`, was considered at the
freeze and dropped: it had been found in 06's test top-50 list, so adding
it would have fitted the lexicon to test results, and it appears only in
the loaded phrase "illegal aliens" rather than as a neutral reference. SHAP over subword models is aggregated to words with a
word-level masker (Kokalj et al., 2021); the pipeline check compares
against known coefficients and on this dataset passes on the anchor's test
run only, so results that use validation runs are outside it (section
6.1), and the randomization sanity checks of Adebayo et al. (2018) were
not run; the identity lexicon does not capture
dialect-correlated false positives (Sap et al., 2019); the bootstrap intervals cover post sampling only, not
SHAP seeds or other splits; transformer runs explain fewer posts per split
than the classical runs (the same-post tables control for this where
stated); the controlled pretraining contrast in RQ3 (07 against 12) is one
seed per side, and the ensemble's members differ in more than pretraining. The
framework audits detectors of extremist content in single posts and is not a
deployment recommendation. How abuse datasets are built and documented
limits what any result on them shows (Vidgen and Derczynski, 2020).
**TODO(author):** no peer-reviewed source for the dataset's collection and
labelling was found (`docs/RELATED_WORK.md`, "Items not verified"); confirm
and cite it before submission.

[^cov]: `results_summary/rq/rq2_lexicon_coverage.csv`.

## TODO(author) summary

1. (Done 2026-12-03: notebook 12, the plain RoBERTa control, ran on
   dataset v2 and is in sections 5 to 8.) More seeds for 07 and 12 would
   turn the one-seed lineage contrast of section 7.1 into a tested one.
2. (Done 2026-11-04: WP3 lexicon freeze, RQ2 and RQ4 re-run.)
3. (Decided 2026-11-04: the two-run SD rule stays primary and the bootstrap
   intervals are reported alongside; sections 6 and 7 say which differences
   pass both.)
4. Validation-split member runs for 11, if RQ3 prose needs member SDs.
5. (Done 2026-12-03: WP10, the zero-shot LLM, ran on a Kaggle GPU with an
   open-weight model, so no dataset text left the kernel; sections 5, 6.5,
   8.1 and 10. Done 2026-12-03: WP9, the layer-wise probes, ran once on a
   Kaggle GPU; sections 7.3 and 8.2c.)
6. A qualitative read of the shared errors, outside the repository; evidence
   or hypothesis status for C3 item 6.
7. Redact slurs in any report-card figure.
8. Make the Kaggle Datasets that hold the external assets available to
   readers before submission (they are uploaded and recorded, but private).
9. Citations: 56 entries of `docs/RELATED_WORK.md` are now cited
    author-year and listed under References. Gaps, with no entry in
    `docs/RELATED_WORK.md` yet: TF-IDF, logistic regression, linear SVMs, the
    perceptron, FastText embeddings and logit pooling (technique list);
    the Wilcoxon signed-rank test, Fisher's exact test and the percentile
    bootstrap (sections 6 to 8); the dataset's collection and labelling
    source (unverified). Add verified entries there before citing them, and
    cite the exact `shap` version from `requirements-lock.txt` in the
    methods section.

## References

Only the entries cited above, copied from `docs/RELATED_WORK.md`, where each
was checked against a primary record on 2026-11-04.

* **Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., Kim, B.
  (2018).** Sanity Checks for Saliency Maps. *NeurIPS 2018*.
  arXiv:1810.03292.
* **Alain, G., Bengio, Y. (2017).** Understanding intermediate layers using
  linear classifier probes. *ICLR 2017* (listed by MLAnthology. Whether it
  was the workshop or main track was not confirmed). arXiv:1610.01644.
* **Aldera, S., Emam, A., Al-Qurishi, M., Alrubaian, M., Alothaim, A. (2021).**
  Online Extremism Detection in Textual Content: A Systematic Literature
  Review. *IEEE Access* 9. DOI 10.1109/ACCESS.2021.3064178.
* **Antypas, D., Camacho-Collados, J. (2023).** Robust Hate Speech Detection
  in Social Media: A Cross-Dataset Empirical Evaluation. *WOAH 2023*,
  pp. 231-242. DOI 10.18653/v1/2023.woah-1.25.
* **Atanasova, P., Simonsen, J. G., Lioma, C., Augenstein, I. (2020).** A
  Diagnostic Study of Explainability Techniques for Text Classification.
  *EMNLP 2020*. ACL Anthology 2020.emnlp-main.263. arXiv:2009.13295.
* **Attanasio, G., Nozza, D., Hovy, D., Baralis, E. (2022).** Entropy-based
  Attention Regularization Frees Unintended Bias Mitigation from Lists.
  *Findings of ACL 2022*. DOI 10.18653/v1/2022.findings-acl.88.
* **Barbieri, F., Camacho-Collados, J., Espinosa-Anke, L., Neves, L.
  (2020).** TweetEval: Unified Benchmark and Comparative Evaluation for Tweet
  Classification. *Findings of EMNLP 2020*.
  DOI 10.18653/v1/2020.findings-emnlp.148.
* **Basile, V., Bosco, C., Fersini, E., Nozza, D., Patti, V., Rangel Pardo,
  F. M., et al. (2019).** SemEval-2019 Task 5: Multilingual Detection of Hate
  Speech Against Immigrants and Women in Twitter (HatEval). *SemEval 2019*.
  DOI 10.18653/v1/S19-2007.
* **Bassignana, E., Basile, V., Patti, V. (2018).** Hurtlex: A Multilingual
  Lexicon of Words to Hurt. *CLiC-it 2018*, CEUR Workshop Proceedings
  Vol-2253, paper 49.
* **Borkan, D., Dixon, L., Sorensen, J., Thain, N., Vasserman, L. (2019).**
  Nuanced Metrics for Measuring Unintended Bias with Real Data for Text
  Classification. *Companion Proceedings of WWW 2019*.
  DOI 10.1145/3308560.3317593. arXiv:1903.04561.
* **Caselli, T., Basile, V., Mitrović, J., Granitzer, M. (2021).** HateBERT:
  Retraining BERT for Abusive Language Detection in English. *WOAH 2021*.
  ACL Anthology 2021.woah-1.3. arXiv:2010.12472.
* **Davidson, T., Warmsley, D., Macy, M., Weber, I. (2017).** Automated Hate
  Speech Detection and the Problem of Offensive Language. *ICWSM 2017*.
  arXiv:1703.04009.
* **Davidson, T., Bhattacharya, D., Weber, I. (2019).** Racial Bias in Hate
  Speech and Abusive Language Detection Datasets. *Third Workshop on Abusive
  Language Online*. DOI 10.18653/v1/W19-3504.
* **DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R.,
  et al. (2020).** ERASER: A Benchmark to Evaluate Rationalized NLP Models.
  *ACL 2020*. ACL Anthology 2020.acl-main.408. arXiv:1911.03429.
* **Dietterich, T. G. (1998).** Approximate Statistical Tests for Comparing
  Supervised Classification Learning Algorithms. *Neural Computation* 10(7).
  DOI 10.1162/089976698300017197.
* **Ding, S., Koehn, P. (2021).** Evaluating Saliency Methods for Neural
  Language Models. *NAACL-HLT 2021*. DOI 10.18653/v1/2021.naacl-main.399.
* **Dixon, L., Li, J., Sorensen, J., Thain, N., Vasserman, L. (2018).**
  Measuring and Mitigating Unintended Bias in Text Classification. *AIES
  2018*. DOI 10.1145/3278721.3278729.
* **Fernandez, M., Asif, M., Alani, H. (2018).** Understanding the Roots of
  Radicalisation on Twitter. *Proceedings of the 10th ACM Conference on Web
  Science*. DOI 10.1145/3201064.3201082.
* **Ferrara, E., Wang, W.-Q., Varol, O., Flammini, A., Galstyan, A. (2016).**
  Predicting Online Extremism, Content Adopters, and Interaction Reciprocity.
  *SocInfo 2016*, LNCS. DOI 10.1007/978-3-319-47874-6_3.
* **Fortuna, P., Nunes, S. (2018).** A Survey on Automatic Detection of Hate
  Speech in Text. *ACM Computing Surveys* 51(4). DOI 10.1145/3232676.
* **Founta, A.-M., Djouvas, C., Chatzakou, D., Leontiadis, I., Blackburn, J.,
  Stringhini, G., et al. (2018).** Large Scale Crowdsourcing and
  Characterization of Twitter Abusive Behavior. *ICWSM 2018*.
  arXiv:1802.00393.
* **Gaikwad, M., Ahirrao, S., Phansalkar, S., Kotecha, K. (2021).** Online
  Extremism Detection: A Systematic Literature Review With Emphasis on
  Datasets, Classification Techniques, Validation Methods, and Tools.
  *IEEE Access* 9. DOI 10.1109/ACCESS.2021.3068313.
* **Garg, S., Perot, V., Limtiaco, N., Taly, A., Chi, E. H., Beutel, A.
  (2019).** Counterfactual Fairness in Text Classification through
  Robustness. *AIES 2019*. DOI 10.1145/3306618.3317950. arXiv:1809.10610.
* **Hewitt, J., Liang, P. (2019).** Designing and Interpreting Probes with
  Control Tasks. *EMNLP-IJCNLP 2019*. DOI 10.18653/v1/D19-1275.
* **Holm, S. (1979).** A Simple Sequentially Rejective Multiple Test
  Procedure. *Scandinavian Journal of Statistics* 6(2), 65-70. JSTOR 4615733.
* **Hooker, S., Erhan, D., Kindermans, P.-J., Kim, B. (2019).** A Benchmark
  for Interpretability Methods in Deep Neural Networks (ROAR). *NeurIPS 2019*
  (Advances in Neural Information Processing Systems 32), 9737-9748.
  arXiv:1806.10758.
* **Jacovi, A., Goldberg, Y. (2020).** Towards Faithfully Interpretable NLP
  Systems: How Should We Define and Evaluate Faithfulness? *ACL 2020*.
  ACL Anthology 2020.acl-main.386. arXiv:2004.03685.
* **Janzing, D., Minorics, L., Blöbaum, P. (2020).** Feature relevance
  quantification in explainable AI: A causal problem. *AISTATS 2020*, PMLR
  108, 2907-2916. arXiv:1910.13413.
* **Kaushik, D., Hovy, E., Lipton, Z. C. (2020).** Learning the Difference
  that Makes a Difference with Counterfactually-Augmented Data. *ICLR 2020*.
  arXiv:1909.12434.
* **Kennedy, B., Jin, X., Mostafazadeh Davani, A., Dehghani, M., Ren, X.
  (2020).** Contextualizing Hate Speech Classifiers with Post-hoc
  Explanation. *ACL 2020*. ACL Anthology 2020.acl-main.483.
  arXiv:2005.02439.
* **Kokalj, E., Škrlj, B., Lavrač, N., Pollak, S., Robnik-Šikonja, M.
  (2021).** BERT meets Shapley: Extending SHAP Explanations to
  Transformer-based Classifiers. *EACL Hackashop on News Media Content
  Analysis and Automated Report Generation*, pp. 16-21. ACL Anthology
  2021.hackashop-1.3.
* **Krishna, S., Han, T., Gu, A., Wu, S., Jabbari, S., Lakkaraju, H.
  (2024).** The Disagreement Problem in Explainable Machine Learning: A
  Practitioner's Perspective. *Transactions on Machine Learning Research*
  (2024). OpenReview jESY2WTZCe. arXiv:2202.01602.
* **Kumar, I. E., Venkatasubramanian, S., Scheidegger, C., Friedler, S.
  (2020).** Problems with Shapley-value-based explanations as feature
  importance measures. *ICML 2020*, PMLR 119. arXiv:2002.11097.
* **Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., et al.
  (2019).** RoBERTa: A Robustly Optimized BERT Pretraining Approach.
  arXiv preprint arXiv:1907.11692.
* **Liu, E. Z., Haghgoo, B., Chen, A. S., Raghunathan, A., Koh, P. W.,
  Sagawa, S., et al. (2021).** Just Train Twice: Improving Group Robustness
  without Training Group Information (JTT). *ICML 2021*, PMLR 139.
  arXiv:2107.09044.
* **Lundberg, S. M., Lee, S.-I. (2017).** A Unified Approach to Interpreting
  Model Predictions (SHAP). *NeurIPS 2017* (Advances in Neural Information
  Processing Systems 30). arXiv:1705.07874.
* **Mathew, B., Saha, P., Yimam, S. M., Biemann, C., Goyal, P.,
  Mukherjee, A. (2021).** HateXplain: A Benchmark Dataset for Explainable
  Hate Speech Detection. *AAAI 2021*, 35(17), 14867-14875.
  DOI 10.1609/aaai.v35i17.17745. arXiv:2012.10289.
* **McNemar, Q. (1947).** Note on the Sampling Error of the Difference
  Between Correlated Proportions or Percentages. *Psychometrika* 12(2).
  DOI 10.1007/BF02295996.
* **Owen, G. (1977).** Values of Games with a Priori Unions. *Lecture Notes in Economics and
  Mathematical Systems*, pp. 76-88. DOI 10.1007/978-3-642-45494-3_7.
* **Prabhakaran, V., Hutchinson, B., Mitchell, M. (2019).** Perturbation
  Sensitivity Analysis to Detect Unintended Model Biases. *EMNLP-IJCNLP
  2019*. DOI 10.18653/v1/D19-1578.
* **Ribeiro, M. T., Wu, T., Guestrin, C., Singh, S. (2020).** Beyond
  Accuracy: Behavioral Testing of NLP Models with CheckList. *ACL 2020*.
  DOI 10.18653/v1/2020.acl-main.442.
* **Röttger, P., Vidgen, B., Nguyen, D., Waseem, Z., Margetts, H.,
  Pierrehumbert, J. (2021).** HateCheck: Functional Tests for Hate Speech
  Detection Models. *ACL-IJCNLP 2021*. DOI 10.18653/v1/2021.acl-long.4.
* **Sagawa, S., Koh, P. W., Hashimoto, T. B., Liang, P. (2020).**
  Distributionally Robust Neural Networks for Group Shifts: On the
  Importance of Regularization for Worst-Case Generalization (Group DRO).
  *ICLR 2020*. arXiv:1911.08731.
* **Saif, H., Dickinson, T., Kastler, L., Fernandez, M., Alani, H. (2017).**
  A Semantic Graph-Based Approach for Radicalisation Detection on Social
  Media. *ESWC 2017*, LNCS. DOI 10.1007/978-3-319-58068-5_35.
* **Sap, M., Card, D., Gabriel, S., Choi, Y., Smith, N. A. (2019).** The
  Risk of Racial Bias in Hate Speech Detection. *ACL 2019*.
  DOI 10.18653/v1/P19-1163.
* **Sap, M., Gabriel, S., Qin, L., Jurafsky, D., Smith, N. A., Choi, Y.
  (2020).** Social Bias Frames: Reasoning about Social and Power
  Implications of Language. *ACL 2020*. DOI 10.18653/v1/2020.acl-main.486.
* **Schmidt, A., Wiegand, M. (2017).** A Survey on Hate Speech Detection
  using Natural Language Processing. *SocialNLP Workshop (EACL 2017)*.
  DOI 10.18653/v1/W17-1101.
* **Shapley, L. S. (1953).** A Value for n-Person Games. In *Contributions
  to the Theory of Games II* (Annals of Mathematics Studies 28).
  DOI 10.1515/9781400881970-018.
* **Slack, D., Hilgard, S., Jia, E., Singh, S., Lakkaraju, H. (2020).**
  Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods.
  *AIES 2020*. DOI 10.1145/3375627.3375830.
* **Sundararajan, M., Najmi, A. (2020).** The Many Shapley Values for Model
  Explanation. *ICML 2020*, PMLR 119. arXiv:1908.08474.
* **Torregrosa, J., Bello-Orgaz, G., Martínez-Cámara, E., Del Ser, J.,
  Camacho, D. (2023).** A survey on extremism analysis using natural language
  processing: definitions, literature review, trends and challenges.
  *Journal of Ambient Intelligence and Humanized Computing* 14(8),
  9869-9905 (published online 2022).
  DOI 10.1007/s12652-021-03658-z.
* **Turpin, M., Michael, J., Perez, E., Bowman, S. R. (2023).** Language
  Models Don't Always Say What They Think: Unfaithful Explanations in
  Chain-of-Thought Prompting. *NeurIPS 2023*. arXiv:2305.04388.
* **Vidgen, B., Derczynski, L. (2020).** Directions in abusive language
  training data, a systematic review: Garbage in, garbage out. *PLOS ONE*
  15(12). DOI 10.1371/journal.pone.0243300.
* **Vidgen, B., Thrush, T., Waseem, Z., Kiela, D. (2021).** Learning from
  the Worst: Dynamically Generated Datasets to Improve Online Hate Detection.
  *ACL 2021*. DOI 10.18653/v1/2021.acl-long.132.
* **Waseem, Z., Hovy, D. (2016).** Hateful Symbols or Hateful People?
  Predictive Features for Hate Speech Detection on Twitter. *NAACL Student
  Research Workshop*. DOI 10.18653/v1/N16-2013.
* **Zampieri, M., Malmasi, S., Nakov, P., Rosenthal, S., Farra, N.,
  Kumar, R. (2019).** Predicting the Type and Target of Offensive Posts in
  Social Media (OLID). *NAACL 2019*. DOI 10.18653/v1/N19-1144.
