"""Fine-tune a sequence classifier with cross-fitting; the fold models predict validation and test.

Version 2 of `transformer_train.py`, which stays as it is because scored
candidates are frozen with it. One file for the Mac and for Kaggle.

It reads one CSV (row_id, text, split, fold, group, label; the label is blank
for validation and test rows, so no metric on them can be computed here) and
writes `predictions.npz` and `run_log.json`:

* out-of-fold probabilities for every training row: for each fold, a model
  fitted on the other folds predicts it;
* validation and test probabilities averaged over those same fold models. No
  model is fitted on all training rows: version 1 did that, and its one or two
  full fits predicted "extremist" far more often than its fold models did
  (34% of validation posts against 25% out-of-fold for BERTweet), so a
  threshold or a stacker chosen on out-of-fold predictions did not carry over.
  The average over the fold models is the same kind of prediction as the
  out-of-fold one, from five times as many models.

The epoch whose predictions are kept is the one with the lowest loss on an
inner development set carved from the rows being fitted (whole near-duplicate
groups), never on the rows being predicted. With several seeds the
probabilities are averaged: the seed ensemble is part of the candidate.

No dataset text and no row id is printed. On Kaggle the job builder prepends a
`CONFIG = {...}` line and the file runs as a script; locally `run()` is called.
This file imports nothing from the repository.
"""

import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

DEFAULTS = {
    "model_id": None,
    "max_length": 128,
    "batch_size": 16,
    "eval_batch_size": 64,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "epochs": 10,
    "patience": 3,
    "warmup_fraction": 0.1,
    "max_grad_norm": 1.0,
    "seeds": [30],
    "inner_dev_fraction": 0.1,
    "reinit_top_layers": 0,
    "rdrop_alpha": 0.0,
    "label_smoothing": 0.0,
    "tokenizer_kwargs": {},
    "preprocess": "none",
    "pip": [],
    "amp": True,
}
DATA_FILENAME = "model_search_data.csv"


def preprocess(text, mode):
    if mode == "cardiff":  # the placeholders the cardiffnlp Twitter models were pretrained with
        return " ".join(
            "@user" if w.startswith("@") and len(w) > 1 else "http" if w.startswith("http") else w
            for w in text.split(" ")
        )
    if mode != "none":
        raise ValueError(f"unknown preprocess mode {mode!r}")
    return text


def fingerprint(frame):
    """A hash of the parsed data file: rows, splits, folds, groups, training labels and text.
    The loop compares it with its own export, so a job that read other data is refused."""
    digest = hashlib.sha256()
    for row in frame.itertuples(index=False):
        label = "" if row.label != row.label else str(int(row.label))
        text_hash = hashlib.sha256(str(row.text).encode("utf-8")).hexdigest()
        digest.update(f"{row.row_id}|{row.split}|{int(row.fold)}|{int(row.group)}|{label}|{text_hash}\n".encode())
    return digest.hexdigest()


def pick_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _reinit_top_layers(model, n_layers):
    if n_layers <= 0:
        return
    encoder = model.base_model.encoder
    for layer in encoder.layer[-n_layers:]:
        layer.apply(model._init_weights)
    pooler = getattr(model.base_model, "pooler", None)
    if pooler is not None:
        pooler.apply(model._init_weights)


def _batches(encoded, order, size, tokenizer, device, labels=None):
    import torch

    for start in range(0, len(order), size):
        rows = order[start:start + size]
        batch = tokenizer.pad({k: [v[i] for i in rows] for k, v in encoded.items()}, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        target = None if labels is None else torch.tensor([labels[i] for i in rows], device=device)
        yield rows, batch, target


def _predict(model, encoded, tokenizer, device, size):
    import numpy as np
    import torch

    order = sorted(range(len(encoded["input_ids"])), key=lambda i: len(encoded["input_ids"][i]))
    probs = np.zeros(len(order))
    model.eval()
    with torch.no_grad():
        for rows, batch, _ in _batches(encoded, order, size, tokenizer, device):
            logits = model(**batch).logits.float()
            probs[rows] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return probs


def fit_predict(config, seed, fit_texts, fit_labels, fit_groups, predict_texts, device):
    """Fit one model; return its probabilities for each list in `predict_texts`, and a log entry."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    started = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], **config["tokenizer_kwargs"])

    def encode(texts):
        return dict(tokenizer(list(texts), truncation=True, max_length=config["max_length"]))

    fit_labels = np.asarray(fit_labels).astype(int)
    fit_groups = np.asarray(fit_groups)
    dev_mask = np.zeros(len(fit_texts), dtype=bool)
    if config["inner_dev_fraction"] > 0:
        groups = np.unique(fit_groups)
        rng.shuffle(groups)
        dev_mask = np.isin(fit_groups, groups[: max(1, round(len(groups) * config["inner_dev_fraction"]))])
    train_rows, dev_rows = np.flatnonzero(~dev_mask), np.flatnonzero(dev_mask)
    encoded = encode(fit_texts)
    train_encoded = {k: [v[i] for i in train_rows] for k, v in encoded.items()}
    dev_encoded = {k: [v[i] for i in dev_rows] for k, v in encoded.items()}
    train_labels, dev_labels = fit_labels[train_rows].tolist(), fit_labels[dev_rows].tolist()
    predict_encoded = [encode(texts) for texts in predict_texts]

    # A checkpoint whose own classifier has another number of classes gets a new two-class head.
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_id"], num_labels=2, ignore_mismatched_sizes=True)
    _reinit_top_layers(model, config["reinit_top_layers"])
    model.to(device)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in named if not any(x in n for x in no_decay)],
             "weight_decay": config["weight_decay"]},
            {"params": [p for n, p in named if any(x in n for x in no_decay)], "weight_decay": 0.0},
        ],
        lr=config["learning_rate"],
    )
    steps_per_epoch = math.ceil(len(train_rows) / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config["warmup_fraction"] * total_steps), total_steps)
    use_amp = device == "cuda" and bool(config["amp"])
    if hasattr(torch.amp, "GradScaler"):  # torch 2.3 and later; the torch.cuda.amp name is deprecated there
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_loss, best_epoch, best_predictions, dev_losses = float("inf"), 0, None, []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = rng.permutation(len(train_rows)).tolist()
        for _, batch, target in _batches(train_encoded, order, config["batch_size"], tokenizer, device, train_labels):
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(**batch).logits
                loss = F.cross_entropy(logits.float(), target, label_smoothing=config["label_smoothing"])
                if config["rdrop_alpha"] > 0:
                    second = model(**batch).logits
                    loss = 0.5 * (loss + F.cross_entropy(second.float(), target,
                                                         label_smoothing=config["label_smoothing"]))
                    log_p, log_q = F.log_softmax(logits.float(), -1), F.log_softmax(second.float(), -1)
                    kl = 0.5 * (F.kl_div(log_p, log_q, log_target=True, reduction="batchmean")
                                + F.kl_div(log_q, log_p, log_target=True, reduction="batchmean"))
                    loss = loss + config["rdrop_alpha"] * kl
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if len(dev_rows):
            dev_probs = np.clip(
                _predict(model, dev_encoded, tokenizer, device, config["eval_batch_size"]), 1e-7, 1 - 1e-7)
            target = np.asarray(dev_labels)
            dev_loss = float(-np.mean(target * np.log(dev_probs) + (1 - target) * np.log(1 - dev_probs)))
        else:
            dev_loss = -float(epoch)  # no development set: keep the last epoch
        if not math.isfinite(dev_loss):
            raise RuntimeError(f"seed {seed}, epoch {epoch}: the development loss is not finite "
                               "(try \"amp\": False or a lower learning rate)")
        dev_losses.append(round(dev_loss, 5))
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            best_predictions = [
                _predict(model, e, tokenizer, device, config["eval_batch_size"]) for e in predict_encoded]
        elif len(dev_rows) and epoch - best_epoch >= config["patience"]:
            break
    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    return best_predictions, {
        "seed": seed, "best_epoch": best_epoch, "epochs_run": len(dev_losses), "inner_dev_loss": dev_losses,
        "fit_rows": int(len(train_rows)), "inner_dev_rows": int(len(dev_rows)),
        "seconds": round(time.time() - started, 1),
    }


def run(config, data_csv, out_dir):
    import numpy as np
    import pandas as pd
    import torch
    import transformers

    config = {**DEFAULTS, **config}
    if not config["model_id"]:
        raise ValueError("config needs a model_id")
    started = time.time()
    device = pick_device()
    frame = pd.read_csv(data_csv, dtype={"row_id": str})
    data_fingerprint = fingerprint(frame)
    frame["text"] = [preprocess(t, config["preprocess"]) for t in frame["text"].astype(str)]
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "validation"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    labels, groups, folds = train["label"].to_numpy(), train["group"].to_numpy(), train["fold"].to_numpy()
    texts = train["text"].tolist()
    fits = []

    def ensemble(fit_rows, predict_texts, what):
        total = None
        for seed in config["seeds"]:
            predictions, entry = fit_predict(
                config, seed, [texts[i] for i in fit_rows], labels[fit_rows], groups[fit_rows], predict_texts, device)
            fits.append({"fit": what, **entry})
            print(f"{what} seed {seed}: best epoch {entry['best_epoch']} of {entry['epochs_run']}, "
                  f"{entry['seconds']:.0f}s", flush=True)
            total = predictions if total is None else [a + b for a, b in zip(total, predictions)]
        assert total is not None, "config has no seeds"
        return [p / len(config["seeds"]) for p in total]

    oof = np.full(len(train), np.nan)
    fold_ids = sorted(set(folds.tolist()))
    validation_probs, test_probs = np.zeros(len(validation)), np.zeros(len(test))
    for k in fold_ids:
        held_out = np.flatnonzero(folds == k)
        oof[held_out], fold_validation, fold_test = ensemble(
            np.flatnonzero(folds != k),
            [[texts[i] for i in held_out], validation["text"].tolist(), test["text"].tolist()], f"fold {k}")
        validation_probs += fold_validation / len(fold_ids)
        test_probs += fold_test / len(fold_ids)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "predictions.npz",
        oof_row_ids=train["row_id"].to_numpy(dtype=str), oof_probs=oof,
        validation_row_ids=validation["row_id"].to_numpy(dtype=str), validation_probs=validation_probs,
        test_row_ids=test["row_id"].to_numpy(dtype=str), test_probs=test_probs,
    )
    log = {
        "config": config, "data_fingerprint": data_fingerprint, "device": device,
        "trainer_version": 2, "validation_and_test_from": "the fold models, averaged",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "seconds": round(time.time() - started, 1), "fits": fits,
    }
    (out_dir / "run_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"done in {log['seconds']:.0f}s on {device}", flush=True)
    return log


if __name__ == "__main__":
    job_config = globals().get("CONFIG")
    if job_config is None:
        raise SystemExit("run through `python -m msearch train-local` or the Kaggle job builder")
    if job_config.get("pip"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *job_config["pip"]], check=True)
    found = sorted(Path("/kaggle/input").rglob(DATA_FILENAME))
    if not found:
        raise SystemExit(f"{DATA_FILENAME} is not attached to this kernel")
    run(job_config, found[0], "/kaggle/working")
