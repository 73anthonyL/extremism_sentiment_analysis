NAME = "stack_r4_singles"
FAMILY = "stack"
DESCRIPTION = ("Logistic regression over the out-of-fold logits of thirteen single-encoder models, one per frozen "
               "encoder of concat_wide_lr. The same thirteen encoders combined late (one number each) instead of "
               "early (all features side by side): tests which way of combining frozen encoders is worth more.")
STACK_OF = ["emb_e5_base_lr", "emb_mpnet_lr", "emb_bge_base_lr", "emb_gte_base_lr", "feat_dynabench_hate_lr",
            "feat_hatebert_lr", "feat_toxicbert_lr", "feat_unbiased_toxic_roberta_lr", "feat_toxigen_roberta_lr",
            "feat_hatexplain_lr", "feat_twroberta_large_hate_lr", "feat_twroberta_hate_multiclass_lr",
            "feat_twroberta_offensive_lr"]
REPEATS = 3

from sklearn.linear_model import LogisticRegression


def build_meta(seed):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
