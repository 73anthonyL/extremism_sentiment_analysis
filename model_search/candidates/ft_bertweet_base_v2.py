NAME = "ft_bertweet_base_v2"
FAMILY = "transformer"
DESCRIPTION = ("BERTweet-base again with trainer version 2: a five-epoch schedule instead of ten, three seeds instead of two, and the fold models predict validation and test. Tests the recipe, not the encoder.")

import components.transformer_train_v2 as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {'model_id': 'vinai/bertweet-base',
 'learning_rate': 2e-05,
 'epochs': 5,
 'patience': 2,
 'batch_size': 16,
 'max_length': 128,
 'seeds': [30, 31, 32],
 'tokenizer_kwargs': {'normalization': True},
 'pip': ['emoji']}
