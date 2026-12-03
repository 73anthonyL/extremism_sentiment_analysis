NAME = "ft_twroberta_large_hate"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned from a Twitter-RoBERTa-large hate-speech classifier (trained by others on other hate-speech datasets), trainer version 2, at half the base models' learning rate.")

import components.transformer_train_v2 as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {'model_id': 'cardiffnlp/twitter-roberta-large-hate-latest',
 'learning_rate': 1e-05,
 'epochs': 5,
 'patience': 2,
 'batch_size': 16,
 'max_length': 128,
 'seeds': [30, 31],
 'preprocess': 'cardiff'}
