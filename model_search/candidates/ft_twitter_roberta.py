NAME = "ft_twitter_roberta"
FAMILY = "transformer"
DESCRIPTION = ("Fine-tuned Twitter-RoBERTa-base, the encoder of notebook 07, with the loop's recipe: learning rate 2e-5, 10% warm-up, up to 10 epochs, best epoch by inner development loss, no class weights, two seeds averaged.")

import components.transformer_train as trainer  # noqa: F401  (frozen with this candidate)

TRAINER_CONFIG = {
    "model_id": "cardiffnlp/twitter-roberta-base",
    "learning_rate": 2e-5,
    "epochs": 10,
    "batch_size": 16,
    "max_length": 128,
    "seeds": [30, 31],
    "preprocess": "cardiff",
}
