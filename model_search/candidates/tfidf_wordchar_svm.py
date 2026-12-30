NAME = "tfidf_wordchar_svm"
FAMILY = "classical"
DESCRIPTION = ("Word 1-2-gram and character 2-5-gram TF-IDF into a linear SVM, with Platt scaling fitted by "
               "5-fold CV inside each fit. The loop's counterpart of notebook 05.")
REPEATS = 3

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC


def build(seed):
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_df=0.95, max_features=50000),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=200000),
        ),
        CalibratedClassifierCV(LinearSVC(C=0.5, random_state=seed), method="sigmoid", cv=5),
    )
