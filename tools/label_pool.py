"""Dataset expansion: draw a pool of unlabelled posts, then ingest its labels.

The dataset was sampled from a public source corpus and labelled by the
authors. This tool draws further candidate posts from the same corpus so the
new chunk matches the old one, and turns the annotators' label exports back
into rows that can be appended to data/dataset.csv. It never writes to
data/dataset.csv or to splits/: appending is a new dataset version and is the
authors' step.

select
    Reads the source CSV and data/dataset.csv and writes a pool folder
    (default external/labelling/pool_v1/, which git ignores):

    pool.csv            candidate_id, source_row, source_label, n_words, text
    candidates.json     [{"id", "text"}], one record per line, read by the
                        labelling page; carries no source label, so the
                        annotators label blind
    pool_meta.json      pool_id, size and target, read by the labelling page
    pool_manifest.json  text-free record of the draw: source sha256, every
                        parameter, the count left after each rule, the stratum
                        targets and what was drawn

    Rules, in order. (1) Source text is put through the same normal form the
    dataset is in (lowercase a-z and single spaces). (2) Only source rows
    before --frame-end are eligible. (3) A text already in the dataset, or
    seen earlier in the source, is dropped. (4) Word count must lie inside the
    dataset's 1st to 99th percentile. (5) The draw is stratified on source
    label x word-count bin, with the proportions of the dataset rows that
    occur in the source, so the new chunk has the old chunk's mix. (6) A
    candidate whose character n-gram TF-IDF cosine to any dataset row, or to
    any candidate already taken, reaches --near-dup-threshold is dropped:
    template families stay out and a new row cannot be a near copy of an
    existing test row. (7) The pool is shuffled, so any prefix of it is a
    random sample of the whole.

ingest
    Reads one or more label exports from the labelling page
    (candidate_id, annotator, label, flag, pool_id; label is E, N or S) and
    writes, under <pool>/ingest/:

    new_rows.csv        Original_Message, Extremism_Label: the first --target
                        resolved posts in pool order, in dataset.csv's format
    disagreements.csv   posts whose annotators disagree with no adjudication,
                        with text, for the authors to settle
    agreement.json      text-free: counts, raw agreement and Cohen's kappa on
                        the posts two annotators both labelled

    A post resolves when every annotator who labelled it gave the same E or N,
    or when a row from the annotator ADJUDICATED settles it. A post everyone
    marked S (unusable) is dropped; any two different labels, S included, are
    a disagreement until adjudicated.

Refused: a pool in which a candidate repeats a dataset row, repeats another
candidate, or is not in the normal form; an export for a different pool, with
an unknown candidate, an unknown label, or two different labels from one
annotator for one post.

USAGE
-----
    python3 tools/label_pool.py select --source <HateSpeechDataset.csv> --frame-end 143000
    python3 tools/label_pool.py ingest --labels <export.csv> [<export.csv> ...]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from repo_paths import DATASET_CSV, REPO_ROOT
from split_protocol import clean_text

DEFAULT_POOL_DIR = REPO_ROOT / "external" / "labelling" / "pool_v1"
RAW_TEXT_COL = "Original_Message"
RAW_LABEL_COL = "Extremism_Label"
LABEL_NAMES = {"E": "EXTREMIST", "N": "NON_EXTREMIST"}
SKIP = "S"
ADJUDICATOR = "ADJUDICATED"
EXPORT_COLUMNS = ["candidate_id", "annotator", "label", "flag", "pool_id"]
POOL_COLUMNS = ["candidate_id", "source_row", "source_label", "n_words", "text"]


class LabelPoolError(Exception):
    """The source, the pool or a label export breaks a rule in the docstring."""


# --------------------------------------------------------------------------
# Text form
# --------------------------------------------------------------------------

def normalise_text(text):
    """The dataset's text form: lowercase a-z words separated by one space."""
    return clean_text(re.sub(r"[^a-z ]", " ", str(text).lower()))


def word_count(text):
    return len(text.split())


def pool_id_of(pool):
    """Short content hash of the pool, tying an export to the pool it labels."""
    body = "\n".join(f"{c}\t{t}" for c, t in zip(pool["candidate_id"], pool["text"]))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dataset_texts(dataset_csv=DATASET_CSV):
    frame = pd.read_csv(dataset_csv, dtype=str, keep_default_na=False)
    if RAW_TEXT_COL not in frame.columns:
        raise LabelPoolError(f"{dataset_csv} has no {RAW_TEXT_COL} column")
    return frame[RAW_TEXT_COL].map(normalise_text)


def load_source(source_csv, text_col="Content", label_col="Label"):
    """Source rows with a 0/1 label, normalised; source_row is the CSV row."""
    frame = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
    for column in (text_col, label_col):
        if column not in frame.columns:
            raise LabelPoolError(f"{source_csv} has no {column} column")
    out = pd.DataFrame({
        "source_row": np.arange(len(frame)),
        "source_label": frame[label_col].str.strip(),
        "raw": frame[text_col],
    })
    out = out[out["source_label"].isin(["0", "1"])].copy()
    out["source_label"] = out["source_label"].astype(int)
    out["text"] = out["raw"].map(normalise_text)
    out["changed_by_normalisation"] = out["text"] != out["raw"]
    return out.drop(columns="raw")


# --------------------------------------------------------------------------
# Pool verification (used by select and by ingest)
# --------------------------------------------------------------------------

def verify_pool(pool, dataset_texts):
    """Raise LabelPoolError unless the pool can be labelled and appended."""
    missing = [c for c in POOL_COLUMNS if c not in pool.columns]
    if missing:
        raise LabelPoolError(f"pool is missing columns: {missing}")
    if pool["candidate_id"].duplicated().any():
        raise LabelPoolError("pool has duplicate candidate_id values")
    if pool["text"].duplicated().any():
        raise LabelPoolError(
            f"pool repeats {int(pool['text'].duplicated().sum())} text(s)")
    not_normal = pool["text"].map(normalise_text) != pool["text"]
    if not_normal.any():
        raise LabelPoolError(
            f"{int(not_normal.sum())} pool text(s) are not in the dataset's text form")
    if (pool["text"].str.len() == 0).any():
        raise LabelPoolError("pool has empty text")
    overlap = pool["text"].isin(set(dataset_texts))
    if overlap.any():
        raise LabelPoolError(
            f"{int(overlap.sum())} pool text(s) are already rows of the dataset")


# --------------------------------------------------------------------------
# select
# --------------------------------------------------------------------------

def _largest_remainder(shares, total):
    """Integer counts summing to `total`, proportional to `shares`."""
    exact = shares / shares.sum() * total
    counts = np.floor(exact).astype(int)
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[: total - counts.sum()]] += 1
    return counts


def _near_duplicate_filter(dataset_texts, shortlist, quotas, threshold, chunk=1000):
    """Greedy pass over the shortlist in its given order.

    Takes a candidate when its stratum still has room and its cosine to every
    dataset row and to every candidate already taken is below the threshold.
    Returns the positions taken and the count dropped as near-duplicates.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 sublinear_tf=True, dtype=np.float32)
    vectorizer.fit(pd.concat([dataset_texts, shortlist["text"]]))
    existing = vectorizer.transform(dataset_texts)
    cands = vectorizer.transform(shortlist["text"])

    strata = shortlist["stratum"].to_numpy()
    remaining = dict(quotas)
    taken = np.zeros(len(shortlist), dtype=bool)
    near_dataset = near_pool = 0
    for start in range(0, len(shortlist), chunk):
        if not any(remaining.values()):
            break
        stop = min(start + chunk, len(shortlist))
        block = cands[start:stop]
        to_existing = np.asarray((block @ existing.T).max(axis=1).todense()).ravel()
        to_cands = (block @ cands[:stop].T).toarray()
        for offset in range(stop - start):
            position = start + offset
            if remaining.get(strata[position], 0) <= 0:
                continue
            if to_existing[offset] >= threshold:
                near_dataset += 1
                continue
            earlier = taken[:position]
            if earlier.any() and to_cands[offset, :position][earlier].max() >= threshold:
                near_pool += 1
                continue
            taken[position] = True
            remaining[strata[position]] -= 1
    return np.flatnonzero(taken), remaining, near_dataset, near_pool


def select_pool(source_csv, dataset_csv=DATASET_CSV, size=2400, target=2000,
                frame_end=None, near_dup_threshold=0.5, oversample=5, seed=30,
                n_length_bins=5, text_col="Content", label_col="Label"):
    """Draw the pool. Returns (pool frame, text-free manifest dict)."""
    if not 0 < near_dup_threshold <= 1:
        raise LabelPoolError("--near-dup-threshold must be in (0, 1]")
    if target > size:
        raise LabelPoolError("--target cannot exceed --size")
    rng = np.random.default_rng(seed)
    dataset_texts = load_dataset_texts(dataset_csv)
    source = load_source(source_csv, text_col, label_col)
    stages = {"source_rows_with_binary_label": int(len(source)),
              "source_rows_changed_by_normalisation":
                  int(source["changed_by_normalisation"].sum())}

    # The old chunk's mix: dataset rows that occur in the source carry a
    # source label, and their word counts set the window and the bins.
    first_seen = source.drop_duplicates("text").set_index("text")
    matched = dataset_texts[dataset_texts.isin(first_seen.index)]
    if matched.empty:
        raise LabelPoolError(
            "no dataset row occurs in the source, so the old chunk's "
            "source-label mix cannot be matched; is this the right source?")
    old = pd.DataFrame({
        "source_label": first_seen.loc[matched.values, "source_label"].to_numpy(),
        "n_words": matched.map(word_count).to_numpy(),
    })
    all_words = dataset_texts.map(word_count)
    low, high = (int(np.floor(all_words.quantile(0.01))),
                 int(np.ceil(all_words.quantile(0.99))))
    inner = np.unique(np.quantile(
        old["n_words"].clip(low, high),
        np.linspace(0, 1, n_length_bins + 1)[1:-1]).round().astype(int))

    def stratum_of(labels, words):
        return pd.Series(labels).astype(str).to_numpy() + "|" + \
            np.searchsorted(inner, words, side="left").astype(str)

    old["stratum"] = stratum_of(old["source_label"].to_numpy(),
                                old["n_words"].clip(low, high).to_numpy())
    old_shares = old["stratum"].value_counts().sort_index()
    quotas = dict(zip(old_shares.index,
                      _largest_remainder(old_shares.to_numpy(float), size)))
    stages["dataset_rows"] = int(len(dataset_texts))
    stages["dataset_rows_found_in_source"] = int(len(matched))

    frame = source if frame_end is None else source[source["source_row"] < frame_end]
    stages["in_frame"] = int(len(frame))
    frame = frame[~frame["text"].isin(set(dataset_texts))]
    stages["after_dropping_dataset_rows"] = int(len(frame))
    frame = frame.drop_duplicates("text")
    stages["after_dropping_repeats"] = int(len(frame))
    frame = frame.assign(n_words=frame["text"].map(word_count))
    frame = frame[frame["n_words"].between(low, high)]
    stages["after_length_window"] = int(len(frame))
    frame = frame.assign(stratum=stratum_of(frame["source_label"].to_numpy(),
                                            frame["n_words"].to_numpy()))

    # Shortlist: a random oversample per stratum, then one random order.
    parts = []
    for stratum, quota in quotas.items():
        members = frame[frame["stratum"] == stratum]
        take = min(len(members), oversample * quota)
        parts.append(members.iloc[rng.permutation(len(members))[:take]])
    shortlist = pd.concat(parts)
    shortlist = shortlist.iloc[rng.permutation(len(shortlist))].reset_index(drop=True)
    stages["shortlisted"] = int(len(shortlist))

    taken, remaining, near_dataset, near_pool = _near_duplicate_filter(
        dataset_texts, shortlist, quotas, near_dup_threshold)
    stages["dropped_near_duplicate_of_dataset"] = int(near_dataset)
    stages["dropped_near_duplicate_of_pool"] = int(near_pool)
    short = {k: int(v) for k, v in remaining.items() if v > 0}
    if short:
        raise LabelPoolError(
            f"strata left short after the near-duplicate pass: {short}; "
            "raise --oversample or lower --size")

    pool = shortlist.iloc[taken]
    pool = pool.iloc[rng.permutation(len(pool))].reset_index(drop=True)
    width = max(4, len(str(len(pool))))
    pool.insert(0, "candidate_id", [f"c{i + 1:0{width}d}" for i in range(len(pool))])
    drawn = pool["stratum"].value_counts().sort_index()
    pool = pool[POOL_COLUMNS]
    verify_pool(pool, dataset_texts)

    manifest = {
        "pool_id": pool_id_of(pool),
        "size": int(len(pool)),
        "target_new_rows": int(target),
        "source": {"file": Path(source_csv).name, "sha256": sha256_file(source_csv),
                   "text_column": text_col, "label_column": label_col},
        "dataset_sha256": sha256_file(dataset_csv),
        "parameters": {"frame_end": frame_end, "near_dup_threshold": near_dup_threshold,
                       "near_dup_similarity": "tf-idf cosine, char_wb 3-5 grams, sublinear tf",
                       "oversample": oversample, "seed": seed,
                       "word_count_window": [low, high],
                       "word_count_bin_upper_edges": [int(e) for e in inner]},
        "stages": stages,
        "strata": {s: {"dataset_rows_found_in_source": int(old_shares[s]),
                       "target": int(quotas[s]), "drawn": int(drawn.get(s, 0))}
                   for s in old_shares.index},
        "pool_source_label_share": round(float(pool["source_label"].mean()), 4),
        "pool_median_words": float(pool["n_words"].median()),
    }
    return pool, manifest


def write_pool(pool, manifest, pool_dir=DEFAULT_POOL_DIR):
    pool_dir = Path(pool_dir)
    if (pool_dir / "pool.csv").exists():
        raise LabelPoolError(
            f"{pool_dir} already holds a pool; labels may exist for it. "
            "Choose another --pool-dir instead of overwriting.")
    pool_dir.mkdir(parents=True, exist_ok=True)
    pool.to_csv(pool_dir / "pool.csv", index=False)
    records = [json.dumps({"id": c, "text": t}, ensure_ascii=True)
               for c, t in zip(pool["candidate_id"], pool["text"])]
    (pool_dir / "candidates.json").write_text("[\n" + ",\n".join(records) + "\n]\n")
    meta = {"pool_id": manifest["pool_id"], "size": manifest["size"],
            "target": manifest["target_new_rows"]}
    (pool_dir / "pool_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (pool_dir / "pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return pool_dir


# --------------------------------------------------------------------------
# ingest
# --------------------------------------------------------------------------

def read_pool(pool_dir=DEFAULT_POOL_DIR):
    path = Path(pool_dir) / "pool.csv"
    if not path.is_file():
        raise LabelPoolError(f"no pool at {path}; run select first")
    return pd.read_csv(path, dtype={"candidate_id": str, "text": str},
                       keep_default_na=False)


def read_exports(paths, pool):
    """All export rows, validated against the pool. One row per (post, annotator)."""
    expected = pool_id_of(pool)
    known = set(pool["candidate_id"])
    frames = []
    for path in paths:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = [c for c in EXPORT_COLUMNS if c not in frame.columns]
        if missing:
            raise LabelPoolError(f"{path}: missing columns {missing}")
        foreign = sorted(set(frame["pool_id"]) - {expected})
        if foreign:
            raise LabelPoolError(
                f"{path}: labels are for pool {foreign}, this pool is {expected}")
        unknown = sorted(set(frame["candidate_id"]) - known)
        if unknown:
            raise LabelPoolError(
                f"{path}: {len(unknown)} candidate id(s) not in the pool, e.g. {unknown[:3]}")
        bad = sorted(set(frame["label"]) - set(LABEL_NAMES) - {SKIP})
        if bad:
            raise LabelPoolError(f"{path}: unknown label value(s) {bad}; expected E, N or S")
        if (frame["annotator"].str.strip() == "").any():
            raise LabelPoolError(f"{path}: a row has no annotator")
        frames.append(frame[EXPORT_COLUMNS])
    if not frames:
        raise LabelPoolError("no label export given")
    rows = pd.concat(frames, ignore_index=True)
    rows["annotator"] = rows["annotator"].str.strip()
    rows["flag"] = rows["flag"].str.strip().isin(["1", "true", "True"])
    key = ["candidate_id", "annotator"]
    conflicting = rows.groupby(key)["label"].nunique()
    conflicting = conflicting[conflicting > 1]
    if len(conflicting):
        who = sorted({a for _, a in conflicting.index})
        raise LabelPoolError(
            f"{len(conflicting)} post(s) carry two different labels from the same "
            f"annotator ({who}); pass only that annotator's latest export")
    return rows.groupby(key, as_index=False).agg(label=("label", "first"),
                                                 flag=("flag", "max"))


def resolve_labels(rows, pool):
    """Final label per candidate, with the reason it has one or not."""
    adjudicated = rows[rows["annotator"] == ADJUDICATOR].set_index("candidate_id")["label"]
    votes = rows[rows["annotator"] != ADJUDICATOR]
    grouped = votes.groupby("candidate_id")["label"].agg(lambda s: tuple(sorted(s)))
    out = []
    for candidate in pool["candidate_id"]:
        given = grouped.get(candidate, ())
        if candidate in adjudicated.index:
            final = adjudicated[candidate]
            status = "adjudicated_unusable" if final == SKIP else "adjudicated"
            final = None if final == SKIP else final
        elif not given:
            final, status = None, "unlabelled"
        elif len(set(given)) > 1:
            final, status = None, "disagreement"
        elif given[0] == SKIP:
            final, status = None, "unusable"
        else:
            final, status = given[0], "agreed" if len(given) > 1 else "single"
        out.append((candidate, final, status, len(given)))
    return pd.DataFrame(out, columns=["candidate_id", "final", "status", "n_annotators"])


def agreement_summary(rows, resolved):
    """Text-free agreement figures; kappa over E/N/S on doubly labelled posts."""
    from sklearn.metrics import cohen_kappa_score

    votes = rows[rows["annotator"] != ADJUDICATOR]
    annotators = sorted(votes["annotator"].unique())
    summary = {
        "annotators": {a: votes.loc[votes["annotator"] == a, "label"]
                       .value_counts().sort_index().to_dict() for a in annotators},
        "status_counts": resolved["status"].value_counts().sort_index().to_dict(),
        "flagged_posts": int(votes.loc[votes["flag"], "candidate_id"].nunique()),
        "pairs": [],
    }
    wide = votes.pivot(index="candidate_id", columns="annotator", values="label")
    for i, first in enumerate(annotators):
        for second in annotators[i + 1:]:
            both = wide[[first, second]].dropna()
            pair = {"annotators": [first, second], "n_both_labelled": int(len(both))}
            if len(both):
                pair["raw_agreement"] = round(float((both[first] == both[second]).mean()), 4)
                same_single_value = both[first].nunique() == 1 and both[second].nunique() == 1
                pair["cohen_kappa"] = None if same_single_value else round(float(
                    cohen_kappa_score(both[first], both[second])), 4)
            summary["pairs"].append(pair)
    return summary


def ingest(label_paths, pool_dir=DEFAULT_POOL_DIR, dataset_csv=DATASET_CSV,
           target=None, out_dir=None):
    pool_dir = Path(pool_dir)
    pool = read_pool(pool_dir)
    verify_pool(pool, load_dataset_texts(dataset_csv))
    rows = read_exports(label_paths, pool)
    resolved = resolve_labels(rows, pool)
    if target is None:
        meta = pool_dir / "pool_meta.json"
        target = json.loads(meta.read_text())["target"] if meta.is_file() else len(pool)

    merged = pool.merge(resolved, on="candidate_id")  # keeps pool order
    usable = merged[merged["final"].notna()].head(target)
    new_rows = pd.DataFrame({RAW_TEXT_COL: usable["text"],
                             RAW_LABEL_COL: usable["final"].map(LABEL_NAMES)})

    votes = rows[rows["annotator"] != ADJUDICATOR].pivot(
        index="candidate_id", columns="annotator", values="label")
    open_cases = merged[merged["status"] == "disagreement"][["candidate_id", "text"]]
    disagreements = open_cases.join(votes, on="candidate_id")

    summary = agreement_summary(rows, resolved)
    summary.update({
        "pool_id": pool_id_of(pool),
        "target_new_rows": int(target),
        "new_rows": int(len(new_rows)),
        "new_rows_by_label": new_rows[RAW_LABEL_COL].value_counts().sort_index().to_dict(),
        "resolved_beyond_target": int(merged["final"].notna().sum() - len(new_rows)),
        "still_needed": int(max(0, target - len(new_rows))),
    })

    out_dir = Path(out_dir) if out_dir else pool_dir / "ingest"
    out_dir.mkdir(parents=True, exist_ok=True)
    new_rows.to_csv(out_dir / "new_rows.csv", index=False)
    disagreements.to_csv(out_dir / "disagreements.csv", index=False)
    (out_dir / "agreement.json").write_text(json.dumps(summary, indent=2) + "\n")
    return new_rows, disagreements, summary, out_dir


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select", help="draw a pool of candidates from the source")
    sel.add_argument("--source", required=True, help="source corpus CSV")
    sel.add_argument("--pool-dir", default=str(DEFAULT_POOL_DIR))
    sel.add_argument("--size", type=int, default=2400,
                     help="candidates to draw; above --target to cover unusable posts")
    sel.add_argument("--target", type=int, default=2000, help="new rows wanted")
    sel.add_argument("--frame-end", type=int, default=None,
                     help="only source rows before this row are eligible")
    sel.add_argument("--near-dup-threshold", type=float, default=0.5)
    sel.add_argument("--oversample", type=int, default=5)
    sel.add_argument("--seed", type=int, default=30)
    sel.add_argument("--text-col", default="Content")
    sel.add_argument("--label-col", default="Label")

    ing = sub.add_parser("ingest", help="turn label exports into append-ready rows")
    ing.add_argument("--labels", nargs="+", required=True, help="export CSV(s)")
    ing.add_argument("--pool-dir", default=str(DEFAULT_POOL_DIR))
    ing.add_argument("--target", type=int, default=None)
    ing.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "select":
            pool, manifest = select_pool(
                args.source, size=args.size, target=args.target,
                frame_end=args.frame_end, near_dup_threshold=args.near_dup_threshold,
                oversample=args.oversample, seed=args.seed,
                text_col=args.text_col, label_col=args.label_col)
            where = write_pool(pool, manifest, args.pool_dir)
            print(f"pool {manifest['pool_id']}: {manifest['size']} candidates -> {where}")
            print(json.dumps(manifest["stages"], indent=2))
        else:
            new_rows, disagreements, summary, where = ingest(
                args.labels, pool_dir=args.pool_dir, target=args.target, out_dir=args.out)
            print(f"{len(new_rows)} of {summary['target_new_rows']} new rows resolved "
                  f"-> {where / 'new_rows.csv'}")
            print(f"{len(disagreements)} open disagreement(s) -> {where / 'disagreements.csv'}")
            print(json.dumps({k: summary[k] for k in
                              ("status_counts", "pairs", "new_rows_by_label",
                               "still_needed")}, indent=2))
    except LabelPoolError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
