NAME = "ft_twitter_roberta_hate"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned from a Twitter-RoBERTa checkpoint already trained on hate-speech datasets, same recipe as ft_twitter_roberta. Carries labels from other datasets.")

import components.transformer_train as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {
    "model_id": "cardiffnlp/twitter-roberta-base-hate-latest",
    "learning_rate": 2e-5,
    "epochs": 10,
    "batch_size": 16,
    "max_length": 128,
    "seeds": [30, 31],
    "preprocess": "cardiff",
}
