NAME = "ft_roberta_base"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned RoBERTa-base (no tweet pretraining), same recipe as ft_twitter_roberta: the general-domain reference.")

import components.transformer_train as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {
    "model_id": "roberta-base",
    "learning_rate": 2e-5,
    "epochs": 10,
    "batch_size": 16,
    "max_length": 128,
    "seeds": [30, 31],
}
