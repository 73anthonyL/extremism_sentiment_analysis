NAME = "nbsvm_word"
FAMILY = "classical"
DESCRIPTION = ("NB-SVM (Wang and Manning 2012): binary word 1-2-gram indicators scaled by the naive-Bayes "
               "log-count ratio, into logistic regression; C chosen inside each fit by 3-fold CV.")
REPEATS = 3

from components.nbsvm import LogCountRatio
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline


def build(seed):
    return make_pipeline(
        CountVectorizer(ngram_range=(1, 2), binary=True, min_df=2),
        LogCountRatio(alpha=1.0),
        LogisticRegressionCV(Cs=[0.1, 0.3, 1, 3, 10, 30], cv=3, scoring="accuracy", max_iter=3000,
                             random_state=seed),
    )
