NAME = "stack_r3_wide_mlp"
FAMILY = "stack"
DESCRIPTION = ("The leader's seven members combined by a neural net instead of logistic regression: five small "
               "multilayer perceptrons (one hidden layer of 16 units, early stopping) over the standardised "
               "out-of-fold logits, their probabilities averaged. Tests whether a non-linear stacker adds anything.")
STACK_OF = ["ft_bertweet_base", "ft_twitter_roberta_hate", "ft_twitter_roberta", "ft_roberta_base",
            "tfidf_wordchar_svm", "emb_e5_base_lr", "feat_dynabench_hate_lr"]
REPEATS = 3

from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_meta(seed):
    nets = [(f"net{i}", MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, early_stopping=True,
                                      validation_fraction=0.15, n_iter_no_change=15, max_iter=500,
                                      random_state=10 * seed + i)) for i in range(5)]
    return make_pipeline(StandardScaler(), VotingClassifier(nets, voting="soft"))
