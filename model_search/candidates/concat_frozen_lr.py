NAME = "concat_frozen_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Five frozen encoders side by side (e5, mpnet, bge-base, gte-base sentence embeddings and the Dynabench "
               "hate-speech features: 3,840 numbers a post), standardised, into logistic regression. The linear "
               "control for concat_frozen_mlp.")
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
    )


def build(seed):
    return make_pipeline(
        _features(), StandardScaler(),
        LogisticRegressionCV(Cs=[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03], cv=3, scoring="accuracy", max_iter=3000,
                             random_state=seed),
    )
