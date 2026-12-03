NAME = "ft_dynabench_hate"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned from the Dynabench round-4 hate-speech RoBERTa (a checkpoint trained by others on another hate-speech dataset), trainer version 2: a five-epoch schedule, and the fold models predict validation and test.")

import components.transformer_train_v2 as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {'model_id': 'facebook/roberta-hate-speech-dynabench-r4-target',
 'learning_rate': 2e-05,
 'epochs': 5,
 'patience': 2,
 'batch_size': 16,
 'max_length': 128,
 'seeds': [30, 31]}
