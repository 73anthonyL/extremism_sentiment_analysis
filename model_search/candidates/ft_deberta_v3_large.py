NAME = "ft_deberta_v3_large"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned DeBERTa-v3-large, trainer version 2, at half the base models' learning rate. "
               "transformers is held at 4.57.6: version 5 loads this checkpoint in half precision, which "
               "mixed-precision training refuses.")

import components.transformer_train_v2 as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {'model_id': 'microsoft/deberta-v3-large',
 'learning_rate': 1e-05,
 'epochs': 5,
 'patience': 2,
 'batch_size': 16,
 'max_length': 128,
 'seeds': [30, 31],
 'pip': ['sentencepiece', 'protobuf', 'transformers==4.57.6']}
