NAME = "feat_twroberta_offensive_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Mean-pooled last-layer states of a frozen Twitter-RoBERTa offensive-language classifier, standardised, into logistic regression. The checkpoint was trained by others on the TweetEval offensive-language tweets.")
REPEATS = 3

from components.hf_features import FrozenFeatures
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(seed):
    return make_pipeline(
        FrozenFeatures("cardiffnlp/twitter-roberta-base-offensive", kind="pooled", preprocess="cardiff"),
        StandardScaler(),
        LogisticRegressionCV(Cs=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], cv=3, scoring="accuracy", max_iter=3000,
                             random_state=seed),
    )
