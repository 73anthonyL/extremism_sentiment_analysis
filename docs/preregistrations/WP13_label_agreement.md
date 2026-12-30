# WP13: agreement between two annotators under the written rules

Fixed on 2026-12-30, before anyone labelled a post of this sample. The dataset
has no inter-annotator agreement figure: every post was labelled by one person,
and the disputed case types were ruled on jointly.

**Question.** Do two people who follow `docs/annotation_rules/rules.md`, working
alone, give the same post the same label?

**Posts.** `data/agreement/sample_v1.csv`, drawn once (seed 30) by
`tools/agreement_study.py sample`: 600 posts in six blocks of 100. Each block
holds 49 of the 294 `pool_v1` posts nobody has labelled and 51 of a simple
random draw of 306 posts from the test split. Twenty practice posts from the
validation split come first, with the study's label shown; they are not counted.

**Procedure.** Both annotators label the same blocks, in the same block order
and in a different order within each block, on a private page. The page shows no
study label for a counted post and neither annotator's labels to the other until
both have submitted, after which labels are locked. They do not discuss posts
before that. They may stop after three blocks or more if both do the same
number; the figures use the blocks both submitted. Differences are then settled
together, each with the rule that decides it.

**Primary figure.** Cohen's kappa on extremist against not extremist, over posts
both could read, with a 95% bootstrap interval over posts. If kappa is near 0.7,
600 posts give an interval of about plus or minus 0.07, and 300 about 0.09.

**Also reported, whatever they show.** Raw agreement, Krippendorff's alpha,
Gwet's AC1, PABAK, agreement on each label separately, the prevalence and bias
indices, the share marked unreadable, the same figures by source of the post and
without the posts either annotator was unsure of, and which rules the settled
differences fall under. On the test posts: each annotator and the settled label
against the study's label, with and without the rows the annotators had already
reviewed together.

**How it is read.** Alpha of 0.80 or more supports firm conclusions from the
labels, and 0.667 to 0.80 tentative ones (Krippendorff's bars). Below 0.667 the
paper says the rules do not yet give reproducible labels, the rules most often
behind a settled difference are revised, and a fresh sample is drawn; this
sample is not relabelled to raise the figure.

**What it is used for.** The settled labels are the study's only labels set by
two people independently of each other and of any model. WP12 scores language
models on them first, because a Claude model helped apply the rules to labels v2.

**Limits.** The two annotators wrote the rules, so this measures how
reproducible the rules are for their authors, not for a newcomer. They may
remember some of the test posts; the 294 new posts are the check on that.
