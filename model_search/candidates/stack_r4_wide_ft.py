NAME = "stack_r4_wide_ft"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of seven members: the neural net and the logistic "
               "regression on thirteen frozen encoders' features, the four fine-tuned base-size encoders, and the "
               "TF-IDF linear SVM. Fixed before the neural net on thirteen encoders was scored.")
STACK_OF = ["concat_wide_mlp", "concat_wide_lr", "ft_bertweet_base", "ft_twitter_roberta_hate", "ft_twitter_roberta",
            "ft_roberta_base", "tfidf_wordchar_svm"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
