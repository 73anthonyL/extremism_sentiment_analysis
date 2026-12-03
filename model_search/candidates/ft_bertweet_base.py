NAME = "ft_bertweet_base"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned BERTweet-base with its tweet normaliser, same recipe as ft_twitter_roberta.")

import components.transformer_train as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {
    "model_id": "vinai/bertweet-base",
    "learning_rate": 2e-5,
    "epochs": 10,
    "batch_size": 16,
    "max_length": 128,
    "seeds": [30, 31],
    "tokenizer_kwargs": {"normalization": True},
    "pip": ["emoji"],
}
