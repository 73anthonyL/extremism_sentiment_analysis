NAME = "feat_dehatebert_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Mean-pooled last-layer states of the frozen DE-LIMIT English hate-speech BERT, standardised, into logistic regression. Trained by others on other hate-speech datasets.")
REPEATS = 3

from components.hf_features import FrozenFeatures
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(seed):
    return make_pipeline(
        FrozenFeatures("Hate-speech-CNERG/dehatebert-mono-english", kind="pooled", preprocess="none"),
        StandardScaler(),
        LogisticRegressionCV(Cs=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], cv=3, scoring="accuracy", max_iter=3000,
                             random_state=seed),
    )
