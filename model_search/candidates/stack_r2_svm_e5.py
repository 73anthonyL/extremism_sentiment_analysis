NAME = "stack_r2_svm_e5"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of two members: the best TF-IDF model and the best "
               "sentence-embedding model. The smallest stack that mixes the two kinds.")
STACK_OF = ["tfidf_wordchar_svm", "emb_e5_base_lr"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
