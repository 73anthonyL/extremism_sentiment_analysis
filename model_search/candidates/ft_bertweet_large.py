NAME = "ft_bertweet_large"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned BERTweet-large with its tweet normaliser, trainer version 2, at half the base models' learning rate.")

import components.transformer_train_v2 as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {'model_id': 'vinai/bertweet-large',
 'learning_rate': 1e-05,
 'epochs': 5,
 'patience': 2,
 'batch_size': 16,
 'max_length': 128,
 'seeds': [30, 31],
 'tokenizer_kwargs': {'normalization': True},
 'pip': ['emoji']}
