"""Run a fine-tune candidate on a Kaggle GPU.

    python kaggle_job.py upload-data            # the training file, as a private Kaggle dataset
    python kaggle_job.py push <candidate>       # build the script kernel and start it
    python kaggle_job.py status <candidate>
    python kaggle_job.py fetch <candidate>      # download its predictions, ingest, screen, decide
    python kaggle_job.py selftest [push|fetch]  # the same path on synthetic text, to check the plumbing

Frozen features, so that no encoder is loaded on this machine (a CPU kernel,
which uses no GPU session and none of the GPU allowance):

    python kaggle_job.py features-push <job> <candidate> [<candidate> ...]
    python kaggle_job.py features-status <job>
    python kaggle_job.py features-fetch <job>   # into the feature cache; then `python -m msearch run ...`

The dataset and every kernel are private. The training file holds dataset
text and the training labels; validation and test labels never leave this
machine. One GPU job at a time: the GPU quota is shared with the notebooks.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

MS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MS_DIR))

from components import transformer_train  # noqa: E402
from msearch import data, loop, report  # noqa: E402
from msearch.store import LoopError, Store  # noqa: E402

KAGGLE = str(Path(sys.executable).with_name("kaggle"))
DATA_SLUG = "esa-model-search-data"
SELFTEST_DATA_SLUG = "esa-model-search-selftest"
ACCELERATOR = "NvidiaTeslaT4"
TRAINER = MS_DIR / "components" / "transformer_train.py"
FEATURES = MS_DIR / "components" / "hf_features.py"
FEATURE_RUNNER = '''

# ---- appended by kaggle_job.py: compute each configured feature set for every post, write the caches
if __name__ == "__main__":
    import json
    import shutil
    import time

    import pandas as pd

    CACHE_DIR = Path("/kaggle/working")
    found = sorted(Path("/kaggle/input").rglob("model_search_data.csv"))
    if not found:
        raise SystemExit("model_search_data.csv is not attached to this kernel")
    texts = pd.read_csv(found[0], dtype={"row_id": str})["text"].astype(str).tolist()
    log = []
    for settings in CONFIG["features"]:
        started = time.time()
        entry = {"settings": settings}
        try:
            extractor = FrozenFeatures(**settings)
            matrix = extractor.transform(texts)
            entry.update(file=extractor._cache_path().name, rows=int(matrix.shape[0]), width=int(matrix.shape[1]),
                         finite=bool(np.isfinite(matrix).all()))
        except Exception as error:  # one checkpoint that will not load must not lose the others
            entry["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        entry["seconds"] = round(time.time() - started, 1)
        print({k: v for k, v in entry.items()}, flush=True)
        log.append(entry)
        _MEMORY.clear()
        try:
            from huggingface_hub import constants
            shutil.rmtree(constants.HF_HUB_CACHE, ignore_errors=True)
        except Exception:
            pass
    Path("/kaggle/working/features_log.json").write_text(json.dumps(log, indent=2) + "\\n")
'''


def kaggle(*args, check=True):
    done = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    output = (done.stdout + done.stderr).strip()
    if check and done.returncode != 0:
        raise LoopError(f"kaggle {' '.join(args[:2])} failed: {output[-600:]}")
    return output


def username():
    for line in kaggle("config", "view").splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise LoopError("the Kaggle CLI is not logged in: run `kaggle auth login`")


def kernel_slug(name):
    return "esa-ms-" + name.replace("_", "-")


def upload(folder, slug, title, note):
    """Create the private dataset, or add a version if it exists."""
    owner = username()
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{owner}/{slug}", "licenses": [{"name": "unknown"}]}, indent=2) + "\n")
    ref = f"{owner}/{slug}"
    exists = subprocess.run([KAGGLE, "datasets", "status", ref], capture_output=True).returncode == 0
    if exists:
        output = kaggle("datasets", "version", "-p", str(folder), "-m", note, "-q")
    else:
        output = kaggle("datasets", "create", "-p", str(folder), "-q")
    for _ in range(40):  # a kernel can attach the dataset only once Kaggle has processed it
        if kaggle("datasets", "status", ref, check=False).strip().lower() == "ready":
            return output
        time.sleep(6)
    raise LoopError(f"{ref} was uploaded but is not ready yet: {kaggle('datasets', 'status', ref, check=False)}")


def push(name, config, data_slug, job_root, gpu=True, source=None):
    """Start a private script kernel: a CONFIG line, then `source` (the trainer unless given)."""
    owner = username()
    folder = job_root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train.py").write_text(f"CONFIG = {config!r}\n\n" + (source or TRAINER.read_text()))
    slug = kernel_slug(name)
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{slug}", "title": slug, "code_file": "train.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
        "dataset_sources": [f"{owner}/{data_slug}"], "competition_sources": [], "kernel_sources": [],
        "model_sources": [],
    }, indent=2) + "\n")
    output = kaggle("kernels", "push", "-p", str(folder), *(["--accelerator", ACCELERATOR] if gpu else []))
    if "error" in output.lower():  # the CLI reports a refused push in its text, with exit code 0
        raise LoopError(f"the kernel was not started: {output[-300:]}")
    return output


def status(name):
    return kaggle("kernels", "status", f"{username()}/{kernel_slug(name)}")


def feature_settings(names):
    """The frozen-feature settings the named candidates use, read from the pipelines they build."""
    from components.hf_features import FrozenFeatures

    settings = []
    for name in names:
        steps = []
        for _, step in loop.load_candidate(name).build(0).steps:  # a pipeline step, or a union of them
            parts = [part for _, part in getattr(step, "transformer_list", [("", step)])]
            steps.extend(part for part in parts if isinstance(part, FrozenFeatures))
        if not steps:
            raise LoopError(f"{name!r} uses no frozen features")
        for step in steps:
            if step.get_params() not in settings:
                settings.append(step.get_params())
    return settings


def fetch_features(job, store, frame):
    """Download a feature job's caches; keep one only if it covers every post of the dataset."""
    import hashlib

    import numpy as np

    from components.hf_features import CACHE_DIR

    folder = store.private / "kaggle_jobs" / f"features-{job}" / "output"
    folder.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{username()}/{kernel_slug('features-' + job)}", "-p", str(folder), "-o", "-q")
    log_path = folder / "features_log.json"
    if not log_path.exists():
        raise LoopError(f"the feature kernel produced no features_log.json: {status('features-' + job)}")
    wanted = {hashlib.sha256(t.encode("utf-8")).hexdigest() for t in frame["text"].tolist()}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for entry in json.loads(log_path.read_text()):
        model = entry["settings"]["model_id"]
        if "error" in entry:
            lines.append(f"{model}: FAILED on Kaggle, {entry['error']}")
            continue
        with np.load(folder / entry["file"], allow_pickle=False) as stored:
            keys, vectors = set(stored["keys"].astype(str).tolist()), stored["vectors"]
            complete = wanted <= keys and bool(np.isfinite(vectors).all())
        if not complete:
            lines.append(f"{model}: REFUSED, the cache does not cover every post ({len(wanted - keys)} missing)")
            continue
        (CACHE_DIR / entry["file"]).write_bytes((folder / entry["file"]).read_bytes())
        lines.append(f"{model}: {entry['rows']} posts x {entry['width']}, {entry['seconds']:.0f}s on Kaggle")
    return lines


def download(name, run_root):
    run_dir = run_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{username()}/{kernel_slug(name)}", "-p", str(run_dir), "-o", "-q")
    for needed in ("predictions.npz", "run_log.json"):
        if not (run_dir / needed).exists():
            raise LoopError(f"the kernel produced no {needed}: {status(name)}")
    return run_dir


def synthetic_csv(path, n=480, seed=0):
    """A training file of made-up text in the real file's format."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    words = [f"word{i}" for i in range(50)]
    texts = [" ".join(list(rng.choice(words, 8)) + (["alpha"] if y else ["beta"])) for y in labels]
    frame = pd.DataFrame({"row_id": [f"syn_{i:06d}" for i in range(n)], "text": texts})
    frame["split"] = np.where(np.arange(n) < 320, "train", np.where(np.arange(n) < 400, "validation", "test"))
    frame["group"] = np.arange(n)
    frame["fold"] = np.where(frame["split"] == "train", np.arange(n) % 5, -1)
    frame["label"] = pd.Series(labels).where(frame["split"] == "train").astype("Int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("upload-data")
    for command in ("push", "status", "fetch"):
        commands.add_parser(command).add_argument("candidate")
    selftest = commands.add_parser("selftest")
    selftest.add_argument("step", choices=("push", "status", "fetch"))
    selftest.add_argument("--cpu", action="store_true", help="run without a GPU (when both GPU sessions are taken)")
    selftest.add_argument("--trainer", default="transformer_train", help="the components/ file to test")
    features = commands.add_parser("features-push")
    features.add_argument("job")
    features.add_argument("candidates", nargs="+")
    for command in ("features-status", "features-fetch"):
        commands.add_parser(command).add_argument("job")
    args = parser.parse_args(argv)
    store = Store()
    try:
        if args.command == "upload-data":
            frame = data.load()
            store.check_pin(data.data_pin())
            path = loop.export_training_csv(store, frame)
            pin = data.data_pin()
            print(upload(path.parent, DATA_SLUG, "ESA model search data",
                         f"{pin['split_version']}, dataset {pin['dataset_sha256'][:12]}"))
        elif args.command == "push":
            candidate = loop._unscored(store, args.candidate)
            if not hasattr(candidate, "TRAINER_CONFIG"):
                raise LoopError(f"{args.candidate!r} is not a fine-tune candidate")
            print(push(args.candidate, candidate.TRAINER_CONFIG, DATA_SLUG, store.private / "kaggle_jobs",
                       source=Path(candidate.trainer.__file__).read_text()))
        elif args.command == "features-push":
            settings = feature_settings(args.candidates)
            # hf_features.py places its cache relative to its own path; as a kernel script it has none
            source = '__file__ = "/kaggle/working/a/b/script.py"\n\n' + FEATURES.read_text() + FEATURE_RUNNER
            print(push("features-" + args.job, {"features": settings}, DATA_SLUG, store.private / "kaggle_jobs",
                       gpu=False, source=source))
            print(f"{len(settings)} feature sets: " + ", ".join(s["model_id"] for s in settings))
        elif args.command == "features-status":
            print(status("features-" + args.job))
        elif args.command == "features-fetch":
            frame = data.load()
            store.check_pin(data.data_pin())
            print("\n".join(fetch_features(args.job, store, frame)))
        elif args.command == "status":
            print(status(args.candidate))
        elif args.command == "fetch":
            frame = data.load()
            store.check_pin(data.data_pin())
            run_dir = download(args.candidate, store.private / "trainer_runs")
            with store.exclusive():
                loop.ingest(store, args.candidate, run_dir, frame)
                record = loop.advance(store, args.candidate, frame)
            print(f"{record['name']}: OOF accuracy {record['cv']['at_threshold']['accuracy']:.4f} | {record['status']}")
            report.write_leaderboard(store)
        elif args.command == "selftest":
            root = MS_DIR.parent / "external" / "model_search_selftest"
            name = "selftest"
            config = {"model_id": "sentence-transformers/all-MiniLM-L6-v2", "epochs": 2, "batch_size": 32,
                      "max_length": 32, "learning_rate": 1e-4, "seeds": [1, 2]}
            if args.step == "push":
                synthetic_csv(root / "data" / transformer_train.DATA_FILENAME)
                print(upload(root / "data", SELFTEST_DATA_SLUG, "ESA model search selftest", "synthetic text"))
                print(push(name, config, SELFTEST_DATA_SLUG, root / "jobs", gpu=not args.cpu,
                           source=(MS_DIR / "components" / f"{args.trainer}.py").read_text()))
            elif args.step == "status":
                print(status(name))
            else:
                import numpy as np
                import pandas as pd

                run_dir = download(name, root / "runs")
                log = json.loads((run_dir / "run_log.json").read_text())
                frame = pd.read_csv(root / "data" / transformer_train.DATA_FILENAME, dtype={"row_id": str})
                assert log["data_fingerprint"] == transformer_train.fingerprint(frame), "fingerprint differs"
                with np.load(run_dir / "predictions.npz") as stored:
                    train = frame[frame["split"] == "train"]
                    assert stored["oof_row_ids"].astype(str).tolist() == train["row_id"].tolist()
                    accuracy = float(((stored["oof_probs"] >= 0.5) == (train["label"].to_numpy() == 1)).mean())
                    sizes = {k: int(stored[k].shape[0]) for k in stored.files if k.endswith("_probs")}
                print(f"selftest ok on {log['device']} (torch {log['torch']}, transformers {log['transformers']}, "
                      f"trainer version {log.get('trainer_version', 1)}), "
                      f"{log['seconds']:.0f}s, {len(log['fits'])} fits, rows {sizes}, "
                      f"synthetic out-of-fold accuracy {accuracy:.3f}")
    except (LoopError, data.DataError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
