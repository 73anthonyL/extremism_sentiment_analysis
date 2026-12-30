NAME = "concat_xl_lr"
FAMILY = "frozen features"
DESCRIPTION = ("Twenty-seven frozen encoders side by side: the thirteen of concat_wide_lr plus fourteen more (three "
               "large sentence encoders, tweet sentiment, emotion and irony models, more hate-speech and toxicity "
               "checkpoints, two political-text encoders, a zero-shot classifier; 22,272 numbers a post), "
               "standardised, into logistic regression. The members were fixed before any of the fourteen was scored.")
REPEATS = 3

from components.feature_bank import FeatureBank
from components.row_space import RowSpace
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SPECS = [
    ("encoder", "intfloat/e5-base-v2", "query: "),
    ("encoder", "sentence-transformers/all-mpnet-base-v2", ""),
    ("encoder", "BAAI/bge-base-en-v1.5", ""),
    ("encoder", "thenlper/gte-base", ""),
    ("features", "facebook/roberta-hate-speech-dynabench-r4-target", "none"),
    ("features", "GroNLP/hateBERT", "none"),
    ("features", "unitary/toxic-bert", "none"),
    ("features", "unitary/unbiased-toxic-roberta", "none"),
    ("features", "tomh/toxigen_roberta", "none"),
    ("features", "Hate-speech-CNERG/bert-base-uncased-hatexplain", "none"),
    ("features", "cardiffnlp/twitter-roberta-large-hate-latest", "cardiff"),
    ("features", "cardiffnlp/twitter-roberta-base-hate-multiclass-latest", "cardiff"),
    ("features", "cardiffnlp/twitter-roberta-base-offensive", "cardiff"),
    ("features", "intfloat/e5-large-v2", "none"),
    ("features", "BAAI/bge-large-en-v1.5", "none"),
    ("features", "sentence-transformers/all-roberta-large-v1", "none"),
    ("features", "vinai/bertweet-base", "none"),
    ("features", "cardiffnlp/twitter-roberta-base-sentiment-latest", "cardiff"),
    ("features", "cardiffnlp/twitter-roberta-base-emotion", "cardiff"),
    ("features", "cardiffnlp/twitter-roberta-base-irony", "cardiff"),
    ("features", "cardiffnlp/twitter-roberta-base-hate-latest", "cardiff"),
    ("features", "SamLowe/roberta-base-go_emotions", "none"),
    ("features", "s-nlp/roberta_toxicity_classifier", "none"),
    ("features", "Hate-speech-CNERG/dehatebert-mono-english", "none"),
    ("features", "launch/POLITICS", "none"),
    ("features", "kornosk/polibertweet-mlm", "none"),
    ("features", "MoritzLaurer/deberta-v3-large-zeroshot-v2.0", "none"),
]


def build(seed):
    return make_pipeline(
        FeatureBank(SPECS), StandardScaler(copy=False), RowSpace(),
        LogisticRegressionCV(Cs=[0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003], cv=3, scoring="accuracy",
                             max_iter=3000, random_state=seed),
    )
