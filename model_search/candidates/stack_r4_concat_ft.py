NAME = "stack_r4_concat_ft"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of six members: the neural net on five frozen "
               "encoders' features, the four fine-tuned base-size encoders, and the TF-IDF linear SVM. The round-3 "
               "leader with its two frozen-feature members replaced by the one model that reads them all.")
STACK_OF = ["concat_frozen_mlp", "ft_bertweet_base", "ft_twitter_roberta_hate", "ft_twitter_roberta",
            "ft_roberta_base", "tfidf_wordchar_svm"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
