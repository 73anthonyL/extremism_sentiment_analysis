"""Where each candidate's errors fall: posts with and without one of the 31 strong words of WP11.

    cd model_search && python error_places.py

Out-of-fold predictions on the training posts, averaged over repeats, twice: at each candidate's own
threshold, and at the threshold where it catches 70% of the extremist posts. Only the second compares
candidates fairly: at its own threshold a more accurate one may flag more posts. Exploratory: the words were chosen on these posts, from other models' SHAP values
(docs/preregistrations/WP11_strong_words.txt). Writes results/error_places.csv; no text, no row id.
"""
import re
import sys

import numpy as np
import pandas as pd
from msearch import data
from msearch.store import MS_DIR, Store

RECALL = 0.70
WORDS = MS_DIR.parent / "docs" / "preregistrations" / "WP11_strong_words.txt"


def has_strong_word(texts):
    lines = (line.strip() for line in WORDS.read_text().splitlines())
    words = {line for line in lines if line and not line.startswith("#")}
    return np.array([bool(words & set(re.findall(r"\w+", text.lower()))) for text in texts])


def places(flagged, y, strong):
    """Error rates in the four groups, and the share of all errors in the two the account predicts."""
    flagged, extremist = np.asarray(flagged, bool), np.asarray(y) == 1
    wrong, predicted = flagged != extremist, extremist != strong
    return {
        "false_alarms_strong_word": flagged[~extremist & strong].mean(),
        "false_alarms_no_strong_word": flagged[~extremist & ~strong].mean(),
        "misses_no_strong_word": (~flagged)[extremist & ~strong].mean(),
        "misses_strong_word": (~flagged)[extremist & strong].mean(),
        "share_of_errors_in_predicted_places": (wrong & predicted).sum() / wrong.sum(),
    }


def threshold_at_recall(prob, y, recall=RECALL):
    return np.quantile(prob[np.asarray(y) == 1], 1 - recall)


def main():
    store, train = Store(), data.part(data.load(), "train")
    store.check_pin(data.data_pin())
    y, ids, strong = train["label"].to_numpy(), train["row_id"].tolist(), has_strong_word(train["text"])
    rows = []
    for record in store.all_results():
        threshold, repeats = record["cv"]["threshold"], store.load_oof(record["name"], ids)
        own = pd.DataFrame([places(p >= threshold, y, strong) for p in repeats]).mean()
        same = pd.DataFrame([places(p >= threshold_at_recall(p, y), y, strong) for p in repeats]).mean()
        rows.append({"candidate": record["name"], "family": record["family"],
                     "oof_accuracy": record["cv"]["at_threshold"]["accuracy"], **own,
                     **same.add_suffix("_at_recall_70")})
    table = pd.DataFrame(rows).sort_values("oof_accuracy", ascending=False)
    table.to_csv(MS_DIR / "results" / "error_places.csv", index=False, float_format="%.4f")
    print(f"{len(table)} candidates; the two predicted places hold {np.mean((y == 1) != strong):.1%} of the posts")
    kept = table[table["oof_accuracy"] >= 0.80]
    print(kept.iloc[[0, 1, 2, -3, -2, -1]].round(3).T.to_string())
    print(kept[["oof_accuracy", *table.columns[3:]]].corr("spearman").iloc[0, 1:].round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
