NAME = "emb_bge_small_lr"
FAMILY = "embedding"
DESCRIPTION = ("Frozen sentence embeddings from BAAI/bge-small-en-v1.5 into logistic regression; C chosen inside each fit "
               "by 3-fold CV. The encoder is not trained.")
REPEATS = 3

from components.embed import FrozenEncoder
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline


def build(seed):
    return make_pipeline(
        FrozenEncoder("BAAI/bge-small-en-v1.5", prefix=""),
        LogisticRegressionCV(Cs=[0.3, 1, 3, 10, 30, 100], cv=3, scoring="accuracy", max_iter=3000, random_state=seed),
    )
