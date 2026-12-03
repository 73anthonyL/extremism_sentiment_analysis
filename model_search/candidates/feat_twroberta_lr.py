NAME = "feat_twroberta_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Mean-pooled last-layer states of frozen Twitter-RoBERTa-base (tweet pretraining only, no labels), standardised, into logistic regression.")
REPEATS = 3

from components.hf_features import FrozenFeatures
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(seed):
    return make_pipeline(
        FrozenFeatures("cardiffnlp/twitter-roberta-base", kind="pooled", preprocess="cardiff"),
        StandardScaler(),
        LogisticRegressionCV(Cs=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], cv=3, scoring="accuracy", max_iter=3000,
                             random_state=seed),
    )
