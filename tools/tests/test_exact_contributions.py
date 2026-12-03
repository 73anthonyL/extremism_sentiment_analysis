"""tools/exact_contributions.py: SHAP against a linear model's exact word contributions.

The fixture is a small word TF-IDF + logistic regression fitted on synthetic
sentences. Its "explainer" is exact by construction (each word's attribution
is the model's own contribution), so the check must report perfect agreement;
the adversarial cases then break one input at a time.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exact_contributions as ec  # noqa: E402
import notebook_kit as nk  # noqa: E402

TECHNIQUE = "01_LOG-REG_TF-IDF"
RUN_ID = "shap-partition_test_seed30"
HOSTILE = ["vermin", "invade", "expel", "filth", "destroy", "traitors"]
NEUTRAL = ["garden", "coffee", "weather", "music", "football", "holiday", "morning", "recipe", "river", "train"]


def sentences(n, seed):
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    for i in range(n):
        label = i % 2
        pool = HOSTILE if label else NEUTRAL
        words = list(rng.choice(pool, size=4, replace=False)) + list(rng.choice(NEUTRAL, size=4, replace=False))
        rng.shuffle(words)
        texts.append(" ".join(dict.fromkeys(words)))
        labels.append(label)
    return texts, labels


def fitted_pipeline(analyzer="word"):
    texts, labels = sentences(120, seed=1)
    ngram_range = (1, 2) if analyzer == "word" else (2, 3)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, sublinear_tf=True)),
        ("clf", LogisticRegression(C=10.0, max_iter=2000)),
    ])
    return pipeline.fit(texts, labels)


@pytest.fixture
def case(tmp_path):
    """A results folder, an external folder and the frames for one exact run."""
    pipeline = fitted_pipeline()
    vectorizer, coefficients, names = ec.linear_parts(pipeline)
    texts, _ = sentences(40, seed=2)
    row_ids = [f"ex_{i:06d}" for i in range(len(texts))]
    exact = ec.exact_contributions(vectorizer, coefficients, names, texts)

    rows, tokens_per_post, values_per_post = [], [], []
    for row_id, text, contributions in zip(row_ids, texts, exact):
        tokens = text.split(" ")
        values = [contributions.get(token, 0.0) for token in tokens]
        tokens_per_post.append(tokens)
        values_per_post.append(values)
        rows += [(row_id, position, token, value) for position, (token, value) in enumerate(zip(tokens, values))]

    results = tmp_path / "results_summary"
    folder = results / TECHNIQUE / "attributions"
    folder.mkdir(parents=True)
    nk.aggregate_word_attributions(tokens_per_post, values_per_post).to_csv(folder / f"{RUN_ID}.csv", index=False)
    (folder / f"{RUN_ID}.json").write_text(json.dumps({
        "technique": TECHNIQUE, "run_id": RUN_ID, "split": "test", "member": None,
        "explainer": nk.EXPLAINER_ID, "n_posts_explained": len(texts), "seed": 30,
        "background_size": 0, "aggregation": "word",
    }))
    unigram = [(name, weight) for name, weight in zip(names, coefficients) if " " not in name]
    pd.DataFrame(unigram, columns=["word", "coefficient"]).to_csv(folder / "coefficients.csv", index=False)

    external = tmp_path / "external"
    local = external / TECHNIQUE / "attributions_local"
    local.mkdir(parents=True)
    local_file = local / f"{RUN_ID}.csv"
    pd.DataFrame(rows, columns=["row_id", "position", "token", "attribution"]).to_csv(local_file, index=False)

    return {
        "results": results, "external": external, "local_file": local_file, "pipeline": pipeline,
        "processed": pd.DataFrame({"row_id": row_ids, "text": texts}),
        "assignments": pd.DataFrame({"row_id": row_ids, "split": "test"}),
    }


def run(case, **overrides):
    arguments = {
        "results_dir": case["results"], "external_root": case["external"], "processed": case["processed"],
        "assignments": case["assignments"], "pipeline": case["pipeline"],
    }
    arguments.update(overrides)
    return ec.check(TECHNIQUE, RUN_ID, **arguments)


def test_an_exact_explainer_agrees_perfectly(case):
    stats = run(case)
    # A post with fewer than MIN_WORDS_PER_POST distinct words is counted but not scored.
    assert stats["n_posts"] == 40 and 35 <= stats["n_posts_scored"] <= 40
    assert stats["within_post_spearman"]["median"] == 1.0
    assert stats["within_post_spearman"]["share_of_posts_at_least_0_8"] == 1.0
    assert stats["post_word_sign_agreement"] == 1.0
    assert stats["word_level"]["spearman_shap_vs_exact"] == 1.0
    assert stats["n_post_words_outside_the_model_vocabulary"] == 0
    assert stats["model"]["n_ngram_features"] > 0


def test_a_bigram_weight_is_shared_by_its_two_words():
    pipeline = fitted_pipeline()
    vectorizer, coefficients, names = ec.linear_parts(pipeline)
    text = "vermin invade"
    contributions = ec.exact_contributions(vectorizer, coefficients, names, [text])[0]
    row = vectorizer.transform([text]).tocsr().getrow(0)
    value_of = {names[j]: coefficients[j] * v for j, v in zip(row.indices, row.data)}
    assert set(value_of) == {"vermin", "invade", "vermin invade"}
    assert contributions["vermin"] == pytest.approx(value_of["vermin"] + value_of["vermin invade"] / 2)
    assert contributions["invade"] == pytest.approx(value_of["invade"] + value_of["vermin invade"] / 2)
    assert sum(contributions.values()) == pytest.approx(sum(value_of.values()))


def test_a_scrambled_explainer_is_measured_as_one(case):
    """The statistic must fall when attributions no longer follow the model: it is not a constant."""
    rng = np.random.default_rng(3)
    frame = pd.read_csv(case["local_file"])
    frame["attribution"] = frame.groupby("row_id")["attribution"].transform(lambda v: rng.permutation(v.to_numpy()))
    frame.to_csv(case["local_file"], index=False)
    rebuilt = nk.aggregate_word_attributions(
        [g["token"].tolist() for _, g in frame.groupby("row_id", sort=False)],
        [g["attribution"].tolist() for _, g in frame.groupby("row_id", sort=False)],
    )
    rebuilt.to_csv(case["results"] / TECHNIQUE / "attributions" / f"{RUN_ID}.csv", index=False)
    stats = run(case)
    assert stats["within_post_spearman"]["median"] < 0.5
    assert stats["within_post_spearman"]["share_of_posts_at_least_0_8"] < 0.2


def test_per_post_file_that_does_not_rebuild_the_committed_table_is_refused(case):
    frame = pd.read_csv(case["local_file"])
    frame.loc[0, "attribution"] += 0.25
    frame.to_csv(case["local_file"], index=False)
    with pytest.raises(ec.ExactContributionError, match="does not reproduce the committed word table"):
        run(case)


def test_post_outside_the_runs_split_is_refused(case):
    assignments = case["assignments"].copy()
    assignments.loc[3, "split"] = "train"
    with pytest.raises(ec.ExactContributionError, match="1 explained post.*not in the test split"):
        run(case, assignments=assignments)


def test_character_level_model_is_refused(case):
    with pytest.raises(ec.ExactContributionError, match="only word-level features"):
        run(case, pipeline=fitted_pipeline(analyzer="char"))


def test_pipeline_that_is_not_vectorizer_plus_linear_model_is_refused(case):
    from sklearn.preprocessing import MaxAbsScaler

    base = case["pipeline"]
    padded = Pipeline([("tfidf", base.named_steps["tfidf"]), ("scale", MaxAbsScaler()), ("clf", base.named_steps["clf"])])
    with pytest.raises(ec.ExactContributionError, match="expected a vectorizer followed by one linear classifier"):
        run(case, pipeline=padded)


def test_member_run_is_refused(case):
    meta_path = case["results"] / TECHNIQUE / "attributions" / f"{RUN_ID}.json"
    meta = json.loads(meta_path.read_text())
    meta["member"] = "A_anchor"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ec.ExactContributionError):
        run(case)


def test_written_check_holds_numbers_only(case):
    stats = run(case)
    path = ec.write_check(TECHNIQUE, RUN_ID, stats, results_dir=case["results"])
    text = path.read_text()
    assert path.name == f"{RUN_ID}{ec.CHECK_SUFFIX}"
    assert "ex_0000" not in text
    assert not any(word in text for word in HOSTILE + NEUTRAL)
    assert json.loads(text)["rule"].startswith("diagnostic")
