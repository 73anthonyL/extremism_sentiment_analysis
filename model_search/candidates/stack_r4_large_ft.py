NAME = "stack_r4_large_ft"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of nine members: logistic regression on twenty-seven "
               "frozen encoders' features, the four fine-tuned base-size encoders, BERTweet-large, "
               "Twitter-RoBERTa-large (hate), the Dynabench hate-speech RoBERTa and the TF-IDF linear SVM. The last "
               "stack of the search, fixed before it was scored.")
STACK_OF = ["concat_xl_lr", "ft_bertweet_base", "ft_twitter_roberta_hate", "ft_twitter_roberta", "ft_roberta_base",
            "ft_bertweet_large", "ft_twroberta_large_hate", "ft_dynabench_hate", "tfidf_wordchar_svm"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
