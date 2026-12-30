NAME = "emb_mpnet_lr"
FAMILY = "embedding"
DESCRIPTION = ("Frozen sentence embeddings from sentence-transformers/all-mpnet-base-v2 into logistic regression; C chosen inside each fit "
               "by 3-fold CV. The encoder is not trained.")
REPEATS = 3

from components.embed import FrozenEncoder
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline


def build(seed):
    return make_pipeline(
        FrozenEncoder("sentence-transformers/all-mpnet-base-v2", prefix=""),
        LogisticRegressionCV(Cs=[0.3, 1, 3, 10, 30, 100], cv=3, scoring="accuracy", max_iter=3000, random_state=seed),
    )
