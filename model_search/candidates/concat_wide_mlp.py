NAME = "concat_wide_mlp"
FAMILY = "neural net on frozen features"
DESCRIPTION = ("The neural net of concat_frozen_mlp (three multilayer perceptrons, one hidden layer of 256 units, "
               "weight decay, early stopping, probabilities averaged) on the thirteen frozen encoders of "
               "concat_wide_lr. The members were fixed before any of the eight new ones was scored.")
REPEATS = 3

from components.embed import FrozenEncoder
from components.hf_features import FrozenFeatures
from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler


def _features():
    return make_union(
        FrozenEncoder("intfloat/e5-base-v2", prefix="query: "),
        FrozenEncoder("sentence-transformers/all-mpnet-base-v2"),
        FrozenEncoder("BAAI/bge-base-en-v1.5"),
        FrozenEncoder("thenlper/gte-base"),
        FrozenFeatures("facebook/roberta-hate-speech-dynabench-r4-target", kind="pooled", preprocess="none"),
        FrozenFeatures("GroNLP/hateBERT", kind="pooled", preprocess="none"),
        FrozenFeatures("unitary/toxic-bert", kind="pooled", preprocess="none"),
        FrozenFeatures("unitary/unbiased-toxic-roberta", kind="pooled", preprocess="none"),
        FrozenFeatures("tomh/toxigen_roberta", kind="pooled", preprocess="none"),
        FrozenFeatures("Hate-speech-CNERG/bert-base-uncased-hatexplain", kind="pooled", preprocess="none"),
        FrozenFeatures("cardiffnlp/twitter-roberta-large-hate-latest", kind="pooled", preprocess="cardiff"),
        FrozenFeatures("cardiffnlp/twitter-roberta-base-hate-multiclass-latest", kind="pooled", preprocess="cardiff"),
        FrozenFeatures("cardiffnlp/twitter-roberta-base-offensive", kind="pooled", preprocess="cardiff"),
    )


def build(seed):
    nets = [(f"net{i}", MLPClassifier(hidden_layer_sizes=(256,), alpha=1.0, learning_rate_init=5e-4, batch_size=64,
                                      early_stopping=True, validation_fraction=0.15, n_iter_no_change=8,
                                      max_iter=200, random_state=10 * seed + i)) for i in range(3)]
    return make_pipeline(_features(), StandardScaler(), VotingClassifier(nets, voting="soft"))
