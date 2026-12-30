NAME = "concat_wide_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Thirteen frozen encoders side by side: the five of concat_frozen_lr plus eight checkpoints that others "
               "trained on hate speech, toxicity or offensive language (10,496 numbers a post), standardised, into "
               "logistic regression. The members were fixed before any of the eight was scored. The linear control "
               "for concat_wide_mlp.")
REPEATS = 3

from components.embed import FrozenEncoder
from components.hf_features import FrozenFeatures
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler


def _features():
    return make_union(
        FrozenEncoder("intfloat/e5-base-v2", prefix="query: "),
        FrozenEncoder("sentence-transformers/all-mpnet-base-v2"),
        FrozenEncoder("BAAI/bge-base-en-v1.5"),
        FrozenEncoder("thenlper/gte-base"),
        FrozenFeatures("facebook/roberta-hate-speech-dynabench-r4-target", kind="pooled", preprocess="none"),
        FrozenFeatures("GroNLP/hateBERT", kind="pooled", preprocess="none"),
        FrozenFeatures("unitary/toxic-bert", kind="pooled", preprocess="none"),
        FrozenFeatures("unitary/unbiased-toxic-roberta", kind="pooled", preprocess="none"),
        FrozenFeatures("tomh/toxigen_roberta", kind="pooled", preprocess="none"),
        FrozenFeatures("Hate-speech-CNERG/bert-base-uncased-hatexplain", kind="pooled", preprocess="none"),
        FrozenFeatures("cardiffnlp/twitter-roberta-large-hate-latest", kind="pooled", preprocess="cardiff"),
        FrozenFeatures("cardiffnlp/twitter-roberta-base-hate-multiclass-latest", kind="pooled", preprocess="cardiff"),
        FrozenFeatures("cardiffnlp/twitter-roberta-base-offensive", kind="pooled", preprocess="cardiff"),
    )


def build(seed):
    return make_pipeline(
        _features(), StandardScaler(),
        LogisticRegressionCV(Cs=[0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01], cv=3, scoring="accuracy",
                             max_iter=3000, random_state=seed),
    )
