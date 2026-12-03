NAME = "stack_r2_all"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of all nine candidates of rounds 1 and 2 that fit "
               "on text: four TF-IDF models and five frozen sentence-embedding models. Members were fixed before "
               "the stack was scored. Base out-of-fold predictions are not re-nested.")
STACK_OF = ["tfidf_word_lr", "tfidf_wordchar_lr", "tfidf_wordchar_svm", "nbsvm_word",
            "emb_mpnet_lr", "emb_bge_small_lr", "emb_bge_base_lr", "emb_e5_base_lr", "emb_gte_base_lr"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
