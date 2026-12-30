NAME = "stack_r3_bertweet_svm_e5"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of three members of three kinds: the fine-tuned "
               "BERTweet, the TF-IDF linear SVM and the frozen e5 embedding model. The previous leader's two "
               "members plus the model that replaced it.")
STACK_OF = ["ft_bertweet_base", "tfidf_wordchar_svm", "emb_e5_base_lr"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
