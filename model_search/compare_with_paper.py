"""The search's final leader against the paper's transformers on the test split (WP11, section 6).

    cd model_search && python compare_with_paper.py

Runs only after `python -m msearch unseal`. Each model keeps its own locked threshold. Writes
results/leader_vs_paper.csv: accuracy, posts only one of the two gets right, exact McNemar p, and
where each model's errors fall (error_places.py). No text, no row id.
"""
import sys

import pandas as pd
from error_places import has_strong_word, places
from msearch import data, evaluate
from msearch.store import MS_DIR, LoopError, Store

sys.path.insert(0, str(MS_DIR.parent / "tools"))
from identity_fpr import load_threshold  # noqa: E402
from probs_artifact import load_technique_probs  # noqa: E402

TECHNIQUES = ("11_MULTI-CHECKPOINT_LOGIT-POOL", "07_TWITTER-ROBERTA_FINE-TUNE", "12_ROBERTA-BASE_FINE-TUNE")


def main():
    store, test = Store(), data.part(data.load(), "test")
    leader = store.state()["leader"]
    if leader not in store.test_scored():
        raise LoopError("unseal first: the leader has no logged test score")
    y, ids, strong = test["label"].to_numpy(), test["row_id"].tolist(), has_strong_word(test["text"])
    threshold = store.result(leader)["cv"]["threshold"]
    flagged = store.load_sealed_test(leader, ids, purpose="unseal") >= threshold
    right = flagged == (y == 1)
    rows = [{"model": leader, "accuracy": right.mean(), **places(flagged, y, strong)}]
    for technique in TECHNIQUES:
        probs = load_technique_probs(technique, "test").set_index("row_id").loc[ids]
        if (probs["y_true"].to_numpy() != y).any():
            raise LoopError(f"{technique}: labels differ from the search's")
        theirs = (probs["y_prob"] >= load_threshold(technique)).to_numpy()
        test_result = evaluate.mcnemar(right, theirs == (y == 1))
        rows.append({"model": technique, "accuracy": (theirs == (y == 1)).mean(),
                     "only_leader_right": test_result["only_a_correct"], "only_this_right": test_result["only_b_correct"],
                     "mcnemar_p": test_result["p_value"], **places(theirs, y, strong)})
    table = pd.DataFrame(rows)
    table.to_csv(MS_DIR / "results" / "leader_vs_paper.csv", index=False, float_format="%.4f")
    print(table.round(3).T.to_string())


if __name__ == "__main__":
    sys.exit(main())
