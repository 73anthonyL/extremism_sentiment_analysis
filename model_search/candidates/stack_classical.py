NAME = "stack_classical"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of the four classical candidates. "
               "Base out-of-fold predictions are not re-nested, so its own out-of-fold score is mildly optimistic; "
               "validation is the clean check.")
STACK_OF = ["tfidf_word_lr", "tfidf_wordchar_lr", "tfidf_wordchar_svm", "nbsvm_word"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
