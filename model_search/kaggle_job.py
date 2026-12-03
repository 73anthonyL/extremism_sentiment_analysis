"""Run a fine-tune candidate on a Kaggle GPU.

    python kaggle_job.py upload-data            # the training file, as a private Kaggle dataset
    python kaggle_job.py push <candidate>       # build the script kernel and start it
    python kaggle_job.py status <candidate>
    python kaggle_job.py fetch <candidate>      # download its predictions, ingest, screen, decide
    python kaggle_job.py selftest [push|fetch]  # the same path on synthetic text, to check the plumbing

The dataset and every kernel are private. The training file holds dataset
text and the training labels; validation and test labels never leave this
machine. One job at a time: the GPU quota is shared with the notebooks.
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


def push(name, config, data_slug, job_root, gpu=True):
    owner = username()
    folder = job_root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train.py").write_text(f"CONFIG = {config!r}\n\n" + TRAINER.read_text())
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
            print(push(args.candidate, candidate.TRAINER_CONFIG, DATA_SLUG, store.private / "kaggle_jobs"))
        elif args.command == "status":
            print(status(args.candidate))
        elif args.command == "fetch":
            frame = data.load()
            store.check_pin(data.data_pin())
            run_dir = download(args.candidate, store.private / "trainer_runs")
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
                print(push(name, config, SELFTEST_DATA_SLUG, root / "jobs", gpu=not args.cpu))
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
                print(f"selftest ok on {log['device']} (torch {log['torch']}, transformers {log['transformers']}), "
                      f"{log['seconds']:.0f}s, {len(log['fits'])} fits, rows {sizes}, "
                      f"synthetic out-of-fold accuracy {accuracy:.3f}")
    except (LoopError, data.DataError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
