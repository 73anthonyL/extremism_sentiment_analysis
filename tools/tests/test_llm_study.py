"""tools/llm_study.py must not send early, leak labels or text, or turn a missing answer into a label."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import llm_study as study

RULES = "## Decide\nA1. Praise of a violent group.\nC1. Insults at one person."
CODES = ["A1", "C1"]
EXAMPLES = [("we love the group", "E", "A1"), ("you are a fool", "N", "C1")]


def message(answer, stop="end_turn"):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return {"stop_reason": stop, "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}], "usage": {"output_tokens": 7}}


GOOD = {"rule": "A1", "words": ["love"], "label": "extremist", "probability": 90}


def test_the_arms_differ_only_by_the_rules_and_the_examples():
    zero, rules, examples = (study.system_prompt(a, RULES, EXAMPLES) for a in study.ARMS)
    assert RULES not in zero and RULES in rules and RULES in examples
    assert "you are a fool" not in rules and "you are a fool" in examples
    assert all(study.READING in p and study.ANSWER in p for p in (zero, rules, examples))
    assert "rule" not in study.answer_schema("zero", CODES)["properties"]


def test_the_model_gets_the_rules_document_the_authors_confirm():
    text = study.rules_text()
    assert study.RULES_MD.read_text().endswith(text + "\n") and "header-includes" not in text


def test_examples_arm_without_examples_is_refused():
    with pytest.raises(study.LLMStudyError):
        study.system_prompt("examples", RULES, [])


def test_no_request_carries_the_study_label_of_its_post():
    posts = {"ex_000001": "first post", "pool_1": "second post"}
    systems = {a: study.system_prompt(a, RULES, EXAMPLES) for a in study.ARMS}
    requests = study.build_requests("claude-opus-5-6", posts, systems, CODES)
    assert len(requests) == 4 * 2 + 1
    for r in requests:
        assert set(r) == {"custom_id", "params"}
        assert r["params"]["messages"][0]["content"].startswith("<post>\n")
        assert not {"temperature", "top_p", "thinking"} & set(r["params"])


def test_a_model_outside_the_list_is_refused():
    with pytest.raises(study.LLMStudyError):
        study.build_requests("claude-opus-5-5", {}, {}, CODES)


def test_shuffling_keeps_the_words_and_is_repeatable():
    text = "one two three four five six seven"
    assert sorted(study.shuffled_words(text, "ex_1").split()) == sorted(text.split())
    assert study.shuffled_words(text, "ex_1") == study.shuffled_words(text, "ex_1") != text


@pytest.mark.parametrize("bad, status", [
    (message(GOOD, "max_tokens"), "max_tokens"),
    (message(GOOD, "refusal"), "refusal"),
    (message(GOOD, "schema_enforcement_failed"), "schema_enforcement_failed"),
    (message("extremist"), "not_json"),
    (message({**GOOD, "label": "maybe"}), "no_label"),
    (message({**GOOD, "probability": 140}), "bad_probability"),
    (message({**GOOD, "probability": True}), "bad_probability"),
    (message({**GOOD, "rule": "Z9"}), "bad_rule"),
])
def test_an_unusable_answer_never_becomes_a_label(bad, status):
    assert study.parse_answer(bad, CODES, "rules") == (status, None)


def test_committed_predictions_hold_no_words_of_the_post():
    frame = study.prediction_frame({"ex_1": study.parse_answer(message(GOOD), CODES, "rules"), "ex_2": ("refusal", None)})
    assert list(frame.columns) == ["post_id", "status", "label", "probability", "rule"]
    assert "love" not in frame.to_csv() and frame.loc[1, "label"] == ""


def test_nothing_is_sent_before_an_author_confirms_the_rules(tmp_path, monkeypatch):
    rules, confirmed = tmp_path / "rules.md", tmp_path / "confirmed.json"
    rules.write_text("---\n---\nA1. x")
    with pytest.raises(study.LLMStudyError, match="not confirmed"):
        study.require_confirmed(confirmed, rules)
    confirmed.write_text(json.dumps({"rules_sha256": study.rules_hash(rules)}))
    study.require_confirmed(confirmed, rules)
    rules.write_text("---\n---\nA1. y")
    with pytest.raises(study.LLMStudyError, match="changed"):
        study.require_confirmed(confirmed, rules)


def test_sending_needs_the_explicit_flag(monkeypatch, capsys):
    monkeypatch.setattr(study, "require_confirmed", lambda: None)
    monkeypatch.setattr(study, "get_client", lambda: pytest.fail("a client was made"))
    assert study.main(["submit", "--model", "claude-opus-5-6"]) == 1
    assert "send-posts-to-anthropic" in capsys.readouterr().err


class FakeBatches:
    def __init__(self, answers):
        self.answers, self.sent = answers, []

    def create(self, requests):
        self.sent.append([r["custom_id"] for r in requests])
        return SimpleNamespace(id=f"b{len(self.sent)}")

    def retrieve(self, _):
        return SimpleNamespace(processing_status="ended")

    def results(self, batch):
        for i in reversed(self.sent[int(batch[1:]) - 1]):
            yield SimpleNamespace(custom_id=i, result=SimpleNamespace(
                type="succeeded", message=SimpleNamespace(to_dict=lambda i=i: self.answers[i])))


def test_only_unanswered_posts_are_sent_again_and_a_refusal_is_final():
    ids = ["rules__a", "rules__b", "rules__c"]
    batches = FakeBatches({ids[0]: message(GOOD), ids[1]: message(GOOD, "refusal"), ids[2]: message("broken")})
    client, state = SimpleNamespace(messages=SimpleNamespace(batches=batches)), {"batches": [], "answers": {}}
    requests = [{"custom_id": i} for i in ids]
    study.submit(client, "m", requests, state)
    assert study.submit(client, "m", requests, state) is None
    for _ in range(4):
        assert study.collect(client, state, CODES) == 0
        study.submit(client, "m", requests, state)
    assert batches.sent == [ids, ids[2:], ids[2:]]
    assert state["answers"][ids[0]][1]["label"] == "E" and state["answers"][ids[2]] == ["not_json", None]


def gold(n=80):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"post_id": [f"p{i}" for i in range(n)], "label": ["E", "N"] * (n // 2),
                         "family": np.arange(n), "strong": rng.random(n) < 0.5})


def answers_for(frame, labels):
    return pd.DataFrame({"post_id": frame["post_id"], "status": "answered", "label": labels, "probability": 0.5, "rule": "A1"})


def test_a_missing_answer_counts_as_wrong():
    frame = gold()
    right = answers_for(frame, frame["label"])
    assert study.score_run(frame, right, draws=50)[0]["accuracy"] == 1
    right.loc[:7, ["status", "label"]] = ["refusal", ""]
    metrics, _ = study.score_run(frame, right, draws=50)
    assert metrics["accuracy"] == pytest.approx(0.9) and metrics["n_without_answer"] == 8


def test_a_run_that_skipped_posts_is_refused():
    frame = gold()
    with pytest.raises(study.LLMStudyError, match="cover"):
        study.score_run(frame, answers_for(frame, frame["label"]).iloc[1:], draws=10)


def test_a_model_that_only_reads_strong_words_shows_the_full_gap():
    frame = gold()
    metrics, _ = study.score_run(frame, answers_for(frame, np.where(frame["strong"], "E", "N")), draws=50)
    assert metrics["false_positive_gap"] == metrics["miss_gap"] == 1


def test_the_committed_examples_are_training_posts_with_their_study_label():
    examples = pd.read_csv(study.EXAMPLES_CSV, dtype=str)
    assert list(examples.columns) == ["row_id", "rule", "label"] and examples["row_id"].is_unique
    split = pd.read_csv(study.SPLIT_ASSIGNMENTS_CSV, dtype=str).set_index("row_id")["split"]
    assert set(examples["row_id"].map(split)) == {"train"}
    labels = pd.read_csv(study.LABELS_V2_CSV, dtype=str).set_index("row_id")
    assert (examples["row_id"].map(labels["label_v2"]).str[0] == examples["label"]).all()
    assert (examples["row_id"].map(labels["basis"]) == examples["rule"]).all()


def test_an_example_from_the_test_split_is_refused():
    rows = pd.DataFrame({"row_id": ["a", "b"], "split": ["train", "test"], "label": ["E", "E"]})
    with pytest.raises(study.LLMStudyError, match="training"):
        study.check_examples(pd.DataFrame({"row_id": ["b"], "label": ["E"], "rule": ["A1"]}), rows, {"b": "x"})
