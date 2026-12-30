NAME = "stack_r3_wide"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of seven members: the four fine-tuned base-size "
               "encoders, the TF-IDF linear SVM, the frozen e5 embedding model and the frozen hate-checkpoint "
               "features. Tests whether the weaker fine-tunes add anything to the three-member stack.")
STACK_OF = ["ft_bertweet_base", "ft_twitter_roberta_hate", "ft_twitter_roberta", "ft_roberta_base",
            "tfidf_wordchar_svm", "emb_e5_base_lr", "feat_dynabench_hate_lr"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
