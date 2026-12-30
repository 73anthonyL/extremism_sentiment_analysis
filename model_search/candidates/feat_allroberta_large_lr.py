NAME = "feat_allroberta_large_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Mean-pooled last-layer states of the frozen all-roberta-large sentence encoder, standardised, into logistic regression. A general-purpose encoder, large size.")
REPEATS = 3

from components.hf_features import FrozenFeatures
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(seed):
    return make_pipeline(
        FrozenFeatures("sentence-transformers/all-roberta-large-v1", kind="pooled", preprocess="none"),
        StandardScaler(),
        LogisticRegressionCV(Cs=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], cv=3, scoring="accuracy", max_iter=3000,
                             random_state=seed),
    )
