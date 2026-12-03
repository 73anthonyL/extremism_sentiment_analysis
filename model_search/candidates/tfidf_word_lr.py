NAME = "tfidf_word_lr"
FAMILY = "classical"
DESCRIPTION = ("Word 1-2-gram TF-IDF into logistic regression; C chosen inside each fit by 3-fold CV. "
               "The loop's counterpart of notebook 01.")
REPEATS = 3

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline


def build(seed):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_df=0.95, max_features=50000),
        LogisticRegressionCV(Cs=[0.3, 1, 3, 10, 30], cv=3, scoring="accuracy", max_iter=3000, random_state=seed),
    )
