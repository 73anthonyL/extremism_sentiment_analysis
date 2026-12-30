"""Where the model search keeps its results, and the rules it may not break.

Two places:

* `model_search/results/` is committed. It holds metrics, configurations and
  the loop state: no dataset text and no row ids.
* `external/model_search/` is ignored by git. It holds per-post predictions
  (out-of-fold, validation, sealed test) and error listings with text.

The rules enforced here:

* the dataset and split may not change under a running loop (hash pin);
* a candidate's code may not change once it has a result (a name is never reused);
* validation metrics are computed once per candidate, and only for a candidate
  that passed out-of-fold screening; it then leads only if it is ahead on the
  out-of-fold and validation posts taken together;
* test predictions are stored sealed and cannot be read until the loop has stopped.
"""

import contextlib
import fcntl
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

MS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MS_DIR.parent
CANDIDATE_SOURCE_DIR = MS_DIR / "candidates"

P_SCREEN_MIN = 0.75   # out-of-fold posts: share of bootstrap draws ahead of the leader
P_CONFIRM_MIN = 0.90  # out-of-fold and validation posts together
STALL_ROUNDS = 3
MAX_ROUNDS = 12

NAME_RE = re.compile(r"^[a-z0-9_]+$")


class LoopError(RuntimeError):
    """A step that the loop's protocol does not allow."""


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


COMPONENT_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+components\.(\w+)", re.MULTILINE)


def source_sha256(path):
    """Hash of a candidate's code: its own file and every `components` module it imports."""
    path = Path(path)
    source = path.read_bytes()
    digest = hashlib.sha256(source)
    for component in sorted(set(COMPONENT_IMPORT_RE.findall(source.decode("utf-8")))):
        digest.update((MS_DIR / "components" / f"{component}.py").read_bytes())
    return digest.hexdigest()


class Store:
    def __init__(self, smoke=False, private_root=None, results_root=None):
        self.smoke = smoke
        if private_root is None:
            private_root = REPO_ROOT / "external" / ("model_search_smoke" if smoke else "model_search")
        self.private = Path(private_root)
        if results_root is None:
            results_root = (self.private / "results") if smoke else (MS_DIR / "results")
        self.results = Path(results_root)
        self.candidates = self.results / "candidates"
        self.state_path = self.results / "loop_state.json"
        self.test_log = self.results / "test_access_log.jsonl"

    # ------------------------------------------------------------------ state
    def state(self):
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {
            "round": 1,
            "leader": None,
            "leaders": [],
            "promotions_this_round": 0,
            "rounds_without_promotion": 0,
            "stopped": False,
            "stop_reason": None,
            "test_unsealed": False,
            "data_pin": None,
        }

    def write_state(self, state):
        self.results.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")

    def check_pin(self, pin):
        """Bind the loop to one dataset and split; refuse any other afterwards."""
        state = self.state()
        if state["data_pin"] is None:
            state["data_pin"] = pin
            self.write_state(state)
            return
        if state["data_pin"] != pin:
            changed = sorted(k for k in set(pin) | set(state["data_pin"]) if pin.get(k) != state["data_pin"].get(k))
            raise LoopError(
                f"the dataset or split changed since the loop started ({', '.join(changed)}); "
                "its results are not comparable with new runs. Start a new loop."
            )

    # -------------------------------------------------------------- candidates
    def result_path(self, name):
        if not NAME_RE.match(name):
            raise LoopError(f"candidate name {name!r}: use lower-case letters, digits and underscores")
        return self.candidates / f"{name}.json"

    def result(self, name):
        path = self.result_path(name)
        if not path.exists():
            raise LoopError(f"no result for candidate {name!r}")
        return json.loads(path.read_text())

    @contextlib.contextmanager
    def exclusive(self):
        """Hold the loop's lock: one process at a time scores, decides or closes a round.
        A second one (a local run and a fetched Kaggle job, say) waits its turn."""
        self.private.mkdir(parents=True, exist_ok=True)
        with open(self.private / ".lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def has_result(self, name):
        return self.result_path(name).exists()

    def write_result(self, record):
        self.candidates.mkdir(parents=True, exist_ok=True)
        self.result_path(record["name"]).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    def all_results(self):
        if not self.candidates.exists():
            return []
        return [json.loads(p.read_text()) for p in sorted(self.candidates.glob("*.json"))]

    def check_source(self, name, sha):
        if self.has_result(name) and self.result(name)["source_sha256"] != sha:
            raise LoopError(
                f"candidates/{name}.py changed after it was scored. A scored candidate is frozen: "
                "copy it to a new name and score that instead."
            )

    # ------------------------------------------------------- per-post arrays
    def _save(self, folder, name, **arrays):
        path = self.private / folder / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    def _load(self, folder, name, row_ids):
        path = self.private / folder / f"{name}.npz"
        if not path.exists():
            raise LoopError(f"{folder}/{name}.npz is missing: run that stage for {name!r} first")
        with np.load(path, allow_pickle=False) as data:
            stored_ids = data["row_ids"].astype(str)
            probs = data["probs"]
        if stored_ids.tolist() != list(row_ids):
            raise LoopError(f"{folder}/{name}.npz was made for other rows than the current split")
        return probs

    def save_oof(self, name, row_ids, probs):
        self._save("oof", name, row_ids=np.asarray(row_ids, dtype=str), probs=np.asarray(probs, dtype=np.float64))

    def load_oof(self, name, row_ids):
        return self._load("oof", name, row_ids)

    def save_full(self, name, validation_ids, validation_probs, test_ids, test_probs):
        self._save("validation", name, row_ids=np.asarray(validation_ids, dtype=str),
                   probs=np.asarray(validation_probs, dtype=np.float64))
        self._save("sealed_test", name, row_ids=np.asarray(test_ids, dtype=str),
                   probs=np.asarray(test_probs, dtype=np.float64))

    def has_full(self, name):
        return (self.private / "validation" / f"{name}.npz").exists()

    def load_validation(self, name, row_ids):
        return self._load("validation", name, row_ids)

    def load_sealed_test(self, name, row_ids, purpose):
        """Test predictions. `purpose` is 'stack' (feeding a stacker, which stores its own
        output sealed and computes nothing) or 'unseal' (scoring, after the loop stopped)."""
        if purpose == "unseal":
            if not self.state()["stopped"]:
                raise LoopError("the test split stays sealed until the loop has stopped")
        elif purpose != "stack":
            raise LoopError(f"unknown purpose {purpose!r} for reading test predictions")
        return self._load("sealed_test", name, row_ids)

    # ------------------------------------------------------------- test log
    def log_test_access(self, entry):
        self.results.mkdir(parents=True, exist_ok=True)
        with open(self.test_log, "a") as handle:
            handle.write(json.dumps({"at_utc": _now(), **entry}, sort_keys=True) + "\n")

    def test_scored(self):
        if not self.test_log.exists():
            return set()
        return {json.loads(line)["candidate"] for line in self.test_log.read_text().splitlines() if line.strip()}
