"""The loop's rules, each proved by a case that must be refused."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MS_DIR))

from msearch import data, evaluate, loop  # noqa: E402
from msearch.store import STALL_ROUNDS, LoopError, Store  # noqa: E402

STRONG = '''
NAME = "{name}"
FAMILY = "classical"
DESCRIPTION = "test candidate"
REPEATS = 2
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
def build(seed):
    return make_pipeline(CountVectorizer(), LogisticRegression(C={c}, max_iter=500))
'''
BLIND = '''
NAME = "{name}"
FAMILY = "classical"
DESCRIPTION = "ignores the text"
REPEATS = 2
from sklearn.dummy import DummyClassifier
def build(seed):
    return DummyClassifier(strategy="prior")
'''


def synthetic_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    filler = [f"w{i}" for i in range(40)]
    texts = []
    for i, label in enumerate(labels):
        words = list(rng.choice(filler, 6))
        if rng.random() < 0.85:
            words.append("alpha" if label else "beta")
        texts.append(" ".join(words) + f" u{i}")
    frame = pd.DataFrame({"row_id": [f"ex_{i:06d}" for i in range(n)], "text": texts, "label": labels})
    frame["split"] = np.where(np.arange(n) < 400, "train", np.where(np.arange(n) < 500, "validation", "test"))
    frame["group"] = data.near_duplicate_groups(frame["text"].tolist())
    return frame


@pytest.fixture
def lab(tmp_path, monkeypatch):
    source = tmp_path / "candidates"
    source.mkdir()
    monkeypatch.setattr(loop, "CANDIDATE_SOURCE_DIR", source)
    store = Store(private_root=tmp_path / "private", results_root=tmp_path / "results")

    def add(name, template=STRONG, c=1.0):
        (source / f"{name}.py").write_text(template.format(name=name, c=c))

    return store, synthetic_frame(), add, source


def test_near_copies_share_a_group_and_a_fold():
    base = [f"post number {i} about a fairly ordinary subject, written out at length" for i in range(60)]
    copies = [t.upper() + " https://example.org/x" for t in base[:20]]
    texts = base + copies
    groups = data.near_duplicate_groups(texts)
    assert all(groups[i] == groups[60 + i] for i in range(20))
    train = pd.DataFrame({"text": texts, "label": [i % 2 for i in range(60)] + [i % 2 for i in range(20)],
                          "group": groups})
    folds = data.fold_ids(train, repeat=0)
    assert all(folds[i] == folds[60 + i] for i in range(20))


def test_a_split_other_than_v2_is_refused(monkeypatch):
    monkeypatch.setattr(data.repo_paths, "SPLIT_VERSION", "split_v1_stratified_70_15_15_seed30")
    with pytest.raises(data.DataError, match="split v2 only"):
        data.load()


def test_a_changed_dataset_or_split_is_refused(lab):
    store = lab[0]
    store.check_pin({"dataset_sha256": "a", "split_sha256": "b"})
    store.check_pin({"dataset_sha256": "a", "split_sha256": "b"})
    with pytest.raises(LoopError, match="split_sha256"):
        store.check_pin({"dataset_sha256": "a", "split_sha256": "c"})


def test_a_scored_candidate_cannot_be_scored_again_or_edited(lab):
    store, frame, add, source = lab
    add("first")
    loop.run_cv(store, "first", frame)
    with pytest.raises(LoopError, match="already has"):
        loop.run_cv(store, "first", frame)
    add("first", c=100.0)
    with pytest.raises(LoopError, match="frozen"):
        loop.fit_full(store, "first", frame)


def test_a_screened_out_candidate_never_has_validation_scored(lab):
    store, frame, add, _ = lab
    add("first")
    add("blind", BLIND)
    loop.run_cv(store, "first", frame)
    assert loop.advance(store, "first", frame)["status"] == "leader"
    loop.run_cv(store, "blind", frame)
    record = loop.advance(store, "blind", frame)
    assert record["status"] == "screened_out"
    assert "validation" not in record and "selection" not in record
    with pytest.raises(LoopError, match="already decided"):
        loop.advance(store, "blind", frame)


STACK = '''
NAME = "{name}"
FAMILY = "stack"
DESCRIPTION = "test stack"
STACK_OF = ["first", "second"]
REPEATS = 2
from sklearn.linear_model import LogisticRegression
def build_meta(seed):
    return LogisticRegression(C={c}, max_iter=500)
'''


def test_a_stack_does_not_fit_its_members_unless_asked(lab):
    store, frame, add, _ = lab
    add("first")
    add("second", c=0.5)
    add("both", template=STACK)
    for name in ("first", "second", "both"):
        loop.run_cv(store, name, frame)
    assert loop.members_without_full(store, "both") == ["first", "second"]
    with pytest.raises(LoopError, match="fit-members"):
        loop.fit_full(store, "both", frame)
    assert not store.has_full("first") and not store.has_full("both")
    loop.fit_full(store, "both", frame, fit_members=True)
    assert store.has_full("first") and store.has_full("second") and store.has_full("both")


def test_the_test_split_is_sealed_until_the_loop_stops_and_scored_once(lab):
    store, frame, add, _ = lab
    add("first")
    loop.run_cv(store, "first", frame)
    loop.advance(store, "first", frame)
    test_ids = data.part(frame, "test")["row_id"].tolist()
    with pytest.raises(LoopError, match="sealed"):
        loop.unseal(store, frame)
    with pytest.raises(LoopError, match="sealed"):
        store.load_sealed_test("first", test_ids, purpose="unseal")
    with pytest.raises(LoopError, match="unknown purpose"):
        store.load_sealed_test("first", test_ids, purpose="a look")
    assert "test" not in store.result("first")
    loop.stop(store, "test")
    assert "test" in loop.unseal(store, frame)[0]
    loop.unseal(store, frame)
    assert len(store.test_log.read_text().splitlines()) == 1
    add("late")
    with pytest.raises(LoopError, match="stopped"):
        loop.run_cv(store, "late", frame)


def test_committed_results_hold_no_text_and_no_row_ids(lab):
    store, frame, add, _ = lab
    add("first")
    loop.run_cv(store, "first", frame)
    loop.advance(store, "first", frame)
    written = "".join(p.read_text() for p in store.results.rglob("*") if p.is_file())
    assert "ex_0" not in written
    assert not any(text in written for text in frame["text"])
    json.loads(store.state_path.read_text())


def test_the_loop_stops_after_rounds_without_a_new_leader(lab):
    store, frame, add, _ = lab
    add("first")
    loop.run_cv(store, "first", frame)
    loop.advance(store, "first", frame)
    state = loop.close_round(store)
    assert state["round"] == 2 and state["rounds_without_promotion"] == 0 and not state["stopped"]
    for _ in range(STALL_ROUNDS):
        state = loop.close_round(store)
    assert state["stopped"] and "without a new leader" in state["stop_reason"]
    with pytest.raises(LoopError):
        loop.close_round(store)


def test_paired_bootstrap_and_mcnemar():
    a = np.array([1] * 90 + [0] * 10, dtype=float)
    b = np.array([1] * 80 + [0] * 20, dtype=float)
    ahead = evaluate.paired_bootstrap(a, b)
    assert ahead["difference"] == pytest.approx(0.10) and ahead["p_a_ahead"] == 1.0
    assert evaluate.paired_bootstrap(a, a)["p_a_ahead"] == 0.0
    assert evaluate.mcnemar(a > 0, b > 0) == {"only_a_correct": 10, "only_b_correct": 0,
                                              "p_value": pytest.approx(2 * 0.5 ** 10)}
    with pytest.raises(ValueError):
        evaluate.paired_bootstrap(a, b[:50])


def test_row_space_gives_an_l2_model_the_same_probabilities():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from components.row_space import RowSpace

    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 900)).astype(np.float32)
    y = (X[:, :4].sum(1) + rng.normal(size=160) > 0).astype(int)
    full, reduced = (make_pipeline(StandardScaler(), *extra, LogisticRegression(C=1e-3, tol=1e-9, max_iter=3000)).fit(X[:120], y[:120])
                     for extra in ([], [RowSpace()]))
    assert reduced[-1].coef_.shape[1] <= 120
    np.testing.assert_allclose(full.predict_proba(X[120:]), reduced.predict_proba(X[120:]), atol=1e-5)


def test_error_places_puts_each_error_in_its_group():
    from error_places import has_strong_word, places, threshold_at_recall

    assert has_strong_word(["The ALIENS came", "nothing here"]).tolist() == [True, False]
    strong = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    flagged = np.array([1, 0, 0, 0, 1, 0, 0, 1])
    out = places(flagged, y, strong)
    assert out["false_alarms_strong_word"] == 0.5 and out["false_alarms_no_strong_word"] == 0
    assert out["misses_no_strong_word"] == pytest.approx(2 / 3) and out["misses_strong_word"] == 0
    assert out["share_of_errors_in_predicted_places"] == 1
    prob = np.linspace(0, 1, 1001)
    assert (prob >= threshold_at_recall(prob, np.ones(1001))).mean() == pytest.approx(0.70, abs=0.002)
