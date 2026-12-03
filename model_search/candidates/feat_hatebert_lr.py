NAME = "feat_hatebert_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Mean-pooled last-layer states of frozen HateBERT (BERT further pretrained on abusive Reddit text, no labels), standardised, into logistic regression.")
REPEATS = 3

from components.hf_features import FrozenFeatures
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(seed):
    return make_pipeline(
        FrozenFeatures("GroNLP/hateBERT", kind="pooled", preprocess="none"),
        StandardScaler(),
        LogisticRegressionCV(Cs=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], cv=3, scoring="accuracy", max_iter=3000,
                             random_state=seed),
    )
