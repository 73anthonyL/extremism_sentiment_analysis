"""The model search loop: score a candidate, compare it with the leader, keep the books.

A candidate goes through these stages, each a function here:

1. `run_cv`     repeated grouped 5-fold cross-validation on the training split.
                Its out-of-fold predictions are the loop's working evidence.
2. `fit_full`   one fit on the whole training split; predictions for validation
                and test are stored. Nothing is scored. Test stays sealed.
3. `advance`    screening against the leader on out-of-fold predictions
                (P_SCREEN_MIN). A candidate that passes has its validation
                metrics computed, once, and becomes the leader if it is ahead
                on the out-of-fold and validation posts together (P_CONFIRM_MIN).
4. `close_round` ends a round and applies the stop rule.
5. `unseal`     after the loop has stopped, scores every model that ever led on
                the test split, once.
"""

import importlib.util
import sys
import time

import numpy as np

from . import data, evaluate
from .store import (CANDIDATE_SOURCE_DIR, MAX_ROUNDS, MS_DIR, P_CONFIRM_MIN, P_SCREEN_MIN, STALL_ROUNDS, LoopError,
                    source_sha256)

if str(MS_DIR) not in sys.path:
    sys.path.insert(0, str(MS_DIR))

EPS = 1e-6
AVERAGED_OUT = ("threshold", "support", "positive_support", "negative_support")


# ------------------------------------------------------------------ candidates
def load_candidate(name):
    path = CANDIDATE_SOURCE_DIR / f"{name}.py"
    if not path.exists():
        raise LoopError(f"no candidate file {path}")
    spec = importlib.util.spec_from_file_location(f"candidate_{name}", path)
    if spec is None or spec.loader is None:
        raise LoopError(f"{path} cannot be imported")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, "NAME", None) != name:
        raise LoopError(f"{path.name}: NAME must be {name!r}")
    for field in ("FAMILY", "DESCRIPTION"):
        if not getattr(module, field, None):
            raise LoopError(f"{path.name}: {field} is missing")
    if hasattr(module, "STACK_OF") == hasattr(module, "build"):
        raise LoopError(f"{path.name}: define either build(seed) or STACK_OF with build_meta(seed)")
    setattr(module, "SOURCE_SHA256", source_sha256(path))
    return module


def _positive_probability(estimator, inputs):
    probs = np.asarray(estimator.predict_proba(inputs), dtype=np.float64)
    probs = probs[:, 1] if probs.ndim == 2 else probs
    if not np.isfinite(probs).all() or probs.min() < 0 or probs.max() > 1:
        raise LoopError("a candidate must return finite probabilities in [0, 1]")
    return probs


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _mean_metrics(per_repeat):
    """Average each numeric metric over the repeats (so counts become mean counts)."""
    out = {}
    for key in per_repeat[0]:
        values = [m[key] for m in per_repeat]
        out[key] = values[0] if key in AVERAGED_OUT else float(np.mean(values))
    return out


def _context(store, allow_other_split=False):
    frame = data.load(allow_other_split=allow_other_split or store.smoke)
    store.check_pin(data.data_pin())
    return frame


# ------------------------------------------------------------------ stage 1
def run_cv(store, name, frame=None):
    """Repeated grouped 5-fold CV on train. Writes the candidate's result with a `cv` block."""
    candidate = load_candidate(name)
    store.check_source(name, candidate.SOURCE_SHA256)
    if store.has_result(name):
        raise LoopError(f"{name!r} already has a cross-validation result")
    state = store.state()
    if state["stopped"]:
        raise LoopError("the loop has stopped; no further candidate is scored in it")
    frame = _context(store) if frame is None else frame
    train = data.part(frame, "train")
    texts, y = train["text"].tolist(), train["label"].to_numpy()
    repeats = int(getattr(candidate, "REPEATS", 3))
    started = time.time()

    base = None
    if hasattr(candidate, "STACK_OF"):
        base = [store.load_oof(b, train["row_id"].tolist()) for b in candidate.STACK_OF]
        repeats = min([repeats] + [b.shape[0] for b in base])
    oof = np.full((repeats, len(train)), np.nan)
    for r in range(repeats):
        folds = data.fold_ids(train, r)
        features = np.column_stack([_logit(b[r]) for b in base]) if base is not None else None
        for k in range(data.N_FOLDS):
            fit_rows, held_out = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            seed = data.BASE_SEED + 1000 * r + k
            if features is not None:
                model = candidate.build_meta(seed).fit(features[fit_rows], y[fit_rows])
                oof[r, held_out] = _positive_probability(model, features[held_out])
            else:
                model = candidate.build(seed).fit([texts[i] for i in fit_rows], y[fit_rows])
                oof[r, held_out] = _positive_probability(model, [texts[i] for i in held_out])
    seconds = time.time() - started

    threshold = evaluate.choose_threshold(np.tile(y, repeats), oof.ravel())
    has_identity = evaluate.identity_mask(texts)
    per_repeat = [evaluate.score(y, oof[r], threshold, has_identity) for r in range(repeats)]
    at_half = [evaluate.score(y, oof[r], 0.5, has_identity) for r in range(repeats)]
    store.save_oof(name, train["row_id"].tolist(), oof)
    record = {
        "name": name,
        "family": candidate.FAMILY,
        "description": candidate.DESCRIPTION,
        "stack_of": list(getattr(candidate, "STACK_OF", [])),
        "configs_tried_outside_cv": int(getattr(candidate, "N_CONFIGS", 1)),
        "source_sha256": candidate.SOURCE_SHA256,
        "round": state["round"],
        "data_pin": data.data_pin(),
        "status": "cv_done",
        "cv": {
            "repeats": repeats,
            "folds": data.N_FOLDS,
            "threshold": threshold,
            "accuracy_by_repeat": [m["accuracy"] for m in per_repeat],
            "accuracy_repeat_sd": float(np.std([m["accuracy"] for m in per_repeat])),
            "at_threshold": _mean_metrics(per_repeat),
            "at_0.5": _mean_metrics(at_half),
            "seconds": round(seconds, 1),
        },
    }
    store.write_result(record)
    return record


# ------------------------------------------------------------------ stage 2
def fit_full(store, name, frame=None):
    """One fit on all of train; store validation and (sealed) test predictions. Scores nothing."""
    candidate = load_candidate(name)
    store.check_source(name, candidate.SOURCE_SHA256)
    if not store.has_result(name):
        raise LoopError(f"{name!r} has no cross-validation result yet")
    if store.has_full(name):
        return
    frame = _context(store) if frame is None else frame
    train, validation, test = (data.part(frame, s) for s in data.SPLITS)
    y = train["label"].to_numpy()
    ids = {s: p["row_id"].tolist() for s, p in (("train", train), ("validation", validation), ("test", test))}
    if hasattr(candidate, "STACK_OF"):
        for b in candidate.STACK_OF:
            fit_full(store, b, frame)
        train_x = np.column_stack(
            [_logit(store.load_oof(b, ids["train"]).mean(axis=0)) for b in candidate.STACK_OF])
        val_x = np.column_stack(
            [_logit(store.load_validation(b, ids["validation"])) for b in candidate.STACK_OF])
        test_x = np.column_stack(
            [_logit(store.load_sealed_test(b, ids["test"], purpose="stack")) for b in candidate.STACK_OF])
        model = candidate.build_meta(data.BASE_SEED).fit(train_x, y)
    else:
        model = candidate.build(data.BASE_SEED).fit(train["text"].tolist(), y)
        val_x, test_x = validation["text"].tolist(), test["text"].tolist()
    store.save_full(name, ids["validation"], _positive_probability(model, val_x),
                    ids["test"], _positive_probability(model, test_x))


# ------------------------------------------------------------------ stage 3
def _oof_correct(store, record, train):
    """Per-post share of repeats in which the candidate is right, at its own threshold."""
    oof = store.load_oof(record["name"], train["row_id"].tolist())
    y = train["label"].to_numpy()
    return np.mean([evaluate.correct(y, oof[r], record["cv"]["threshold"]) for r in range(oof.shape[0])], axis=0)


def advance(store, name, frame=None):
    """Screen against the leader; if it passes, look at validation once and decide."""
    record = store.result(name)
    if record["status"] != "cv_done":
        raise LoopError(f"{name!r} was already decided: {record['status']}")
    state = store.state()
    if state["stopped"]:
        raise LoopError("the loop has stopped")
    frame = _context(store) if frame is None else frame
    train, validation = data.part(frame, "train"), data.part(frame, "validation")
    leader = store.result(state["leader"]) if state["leader"] else None

    if leader is not None:
        comparison = evaluate.paired_bootstrap(
            _oof_correct(store, record, train), _oof_correct(store, leader, train), train["group"].to_numpy())
        record["screening"] = {"against": leader["name"], "p_ahead_min": P_SCREEN_MIN, **comparison}
        if not (comparison["difference"] > 0 and comparison["p_a_ahead"] >= P_SCREEN_MIN):
            record["status"] = "screened_out"
            store.write_result(record)
            return record
    else:
        record["screening"] = {"against": None, "note": "first candidate: no leader to screen against"}

    # Shortlisted: the one look at validation for this candidate.
    fit_full(store, name, frame)
    y_val = validation["label"].to_numpy()
    val_ids = validation["row_id"].tolist()
    threshold = record["cv"]["threshold"]
    probs = store.load_validation(name, val_ids)
    record["validation"] = evaluate.score(
        y_val, probs, threshold, evaluate.identity_mask(validation["text"].tolist()))
    mine = evaluate.correct(y_val, probs, threshold)
    mine_all = np.concatenate([_oof_correct(store, record, train), mine])
    record["selection"] = {"posts": int(len(mine_all)), "accuracy": float(mine_all.mean())}
    promote = True
    if leader is not None:
        theirs = evaluate.correct(y_val, store.load_validation(leader["name"], val_ids), leader["cv"]["threshold"])
        record["validation_vs_leader"] = {
            "against": leader["name"],
            "accuracy_difference": float(mine.mean() - theirs.mean()),
            **evaluate.mcnemar(mine, theirs),
        }
        confirmation = evaluate.paired_bootstrap(
            mine_all,
            np.concatenate([_oof_correct(store, leader, train), theirs]),
            np.concatenate([train["group"].to_numpy(), validation["group"].to_numpy()]),
        )
        record["confirmation"] = {"against": leader["name"], "p_ahead_min": P_CONFIRM_MIN, **confirmation}
        promote = confirmation["difference"] > 0 and confirmation["p_a_ahead"] >= P_CONFIRM_MIN
    if promote:
        record["status"] = "leader"
        if leader is not None:
            leader["status"] = "former_leader"
            store.write_result(leader)
        state["leader"] = name
        state["leaders"].append({"name": name, "round": state["round"]})
        state["promotions_this_round"] += 1
        store.write_state(state)
    else:
        record["status"] = "not_confirmed"
    store.write_result(record)
    return record


# ------------------------------------------------------------------ stage 4
def close_round(store):
    """End the round. A round's first leader does not count as a gain; later promotions do."""
    state = store.state()
    if state["stopped"]:
        raise LoopError("the loop has already stopped")
    first_leader_only = len(state["leaders"]) == 1 and state["leaders"][0]["round"] == state["round"]
    gained = state["promotions_this_round"] > (1 if first_leader_only else 0)
    state["rounds_without_promotion"] = 0 if gained or first_leader_only else state["rounds_without_promotion"] + 1
    if state["rounds_without_promotion"] >= STALL_ROUNDS:
        state["stopped"], state["stop_reason"] = True, f"{STALL_ROUNDS} rounds in a row without a new leader"
    elif state["round"] >= MAX_ROUNDS:
        state["stopped"], state["stop_reason"] = True, f"reached the cap of {MAX_ROUNDS} rounds"
    else:
        state["round"] += 1
    state["promotions_this_round"] = 0
    store.write_state(state)
    return state


def stop(store, reason):
    """Stop the loop early (the user's call)."""
    state = store.state()
    state["stopped"], state["stop_reason"] = True, reason
    store.write_state(state)
    return state


# ------------------------------------------------------------------ stage 5
def unseal(store, frame=None):
    """Score every model that ever led on the test split, once each. Only after the loop stopped."""
    state = store.state()
    if not state["stopped"]:
        raise LoopError("the test split stays sealed until the loop has stopped")
    frame = _context(store) if frame is None else frame
    test = data.part(frame, "test")
    y, ids = test["label"].to_numpy(), test["row_id"].tolist()
    has_identity = evaluate.identity_mask(test["text"].tolist())
    already = store.test_scored()
    previous, rows = None, []
    for entry in state["leaders"]:
        name = entry["name"]
        record = store.result(name)
        probs = store.load_sealed_test(name, ids, purpose="unseal")
        right = evaluate.correct(y, probs, record["cv"]["threshold"])
        if name not in already:
            record["test"] = evaluate.score(y, probs, record["cv"]["threshold"], has_identity)
            if previous is not None:
                record["test_vs_previous_leader"] = {"against": previous[0], **evaluate.mcnemar(right, previous[1])}
            store.write_result(record)
            store.log_test_access({"candidate": name, "led_from_round": entry["round"],
                                   "accuracy": record["test"]["accuracy"]})
        rows.append(record)
        previous = (name, right)
    state["test_unsealed"] = True
    store.write_state(state)
    return rows
