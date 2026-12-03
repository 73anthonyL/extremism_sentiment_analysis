NAME = "tfidf_wordchar_lr"
FAMILY = "classical"
DESCRIPTION = ("Word 1-2-gram and character 2-5-gram TF-IDF, concatenated, into logistic regression; "
               "C chosen inside each fit by 3-fold CV.")
REPEATS = 3

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline, make_union


def build(seed):
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_df=0.95, max_features=50000),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=200000),
        ),
        LogisticRegressionCV(Cs=[1, 3, 10, 30, 100], cv=3, scoring="accuracy", max_iter=3000, random_state=seed),
    )
