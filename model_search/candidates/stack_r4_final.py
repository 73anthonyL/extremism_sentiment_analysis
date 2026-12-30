NAME = "stack_r4_final"
FAMILY = "stack"
DESCRIPTION = ("The nine members of stack_r4_large_ft and DeBERTa-v3-large, nothing else changed. The one stack "
               "allowed after DeBERTa-v3-large by the rule in rounds/round_04.md.")
STACK_OF = ["concat_xl_lr", "ft_bertweet_base", "ft_twitter_roberta_hate", "ft_twitter_roberta", "ft_roberta_base",
            "ft_bertweet_large", "ft_twroberta_large_hate", "ft_dynabench_hate", "ft_deberta_v3_large",
            "tfidf_wordchar_svm"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
