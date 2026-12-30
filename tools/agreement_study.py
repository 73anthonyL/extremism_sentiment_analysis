"""WP13: do two people label the same posts the same way under docs/annotation_rules/rules.md?

    python3 tools/agreement_study.py sample   # once: draw the posts, data/agreement/sample_v1.csv
    python3 tools/agreement_study.py page     # build external/labelling/agreement_v2/index.html
    python3 tools/agreement_study.py score export.json

sample  Draws 600 posts in six blocks of 100. Each block holds 49 of the 294
        pool_v1 posts nobody has labelled and 51 posts of the test split (306, a
        simple random draw). Both annotators get the same blocks, so they label
        the same posts whether they stop after three blocks or do all six. 20
        practice posts from the validation split, each settled by a different
        ruling, come first and are never counted. The file holds ids only and is
        never redrawn: `sample` refuses to overwrite it.
page    Fills tools/agreement_page/index.html with the post texts and the rules.
        The page carries dataset text, so it is written under external/ (not
        committed) and published as a private artifact. It never contains the
        study's labels for a counted post.
score   Reads the JSON the page exports after both annotators have submitted
        and writes data/agreement/labels_v1.csv (one line per post, ids and
        labels only) and results_summary/rq/rq0_label_agreement.csv.

Statistics. The two labels are compared on posts both annotators could read
(extremist or not); how often a post was marked unreadable is reported beside
them, and `three labels` repeats the coefficients with "unreadable" as a third
category. Raw agreement, Cohen's kappa (the primary statistic), Krippendorff's
alpha (nominal), Gwet's AC1 and PABAK, because kappa falls when one label is
rare; agreement on each label separately; and the prevalence and bias indices.
Intervals are 95% percentile bootstrap intervals over posts (2,000 draws). For
the posts of the test split, each annotator and their settled labels are also
compared with the study's label (labels_v2.csv), with and without the rows
whose label the annotators had already reviewed together.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from repo_paths import DATA_DIR, DOCS_DIR, EXTERNAL_DIR, RANDOM_SEED, REPO_ROOT, RQ_DIR, SPLIT_ASSIGNMENTS_CSV  # noqa: E402

SAMPLE_CSV = DATA_DIR / "agreement" / "sample_v1.csv"
LABELS_CSV = DATA_DIR / "agreement" / "labels_v1.csv"
AGREEMENT_CSV = RQ_DIR / "rq0_label_agreement.csv"
LABELS_V2_CSV = DATA_DIR / "labels" / "labels_v2.csv"
RULINGS_JSON = DATA_DIR / "labels" / "case_rulings_v1.json"
POOL_LABELS_CSV = DATA_DIR / "expansion" / "pool_v1_labels.csv"
POOL_CSV = EXTERNAL_DIR / "labelling" / "pool_v1" / "pool.csv"
RULES_MD = DOCS_DIR / "annotation_rules" / "rules.md"
TEMPLATE = Path(__file__).resolve().parent / "agreement_page" / "index.html"
PAGE_OUT = EXTERNAL_DIR / "labelling" / "agreement_v2" / "index.html"

BLOCKS, BLOCK_SIZE, POOL_PER_BLOCK = 6, 100, 49
PRACTICE_CODES = ("A1", "A2", "A3", "A4", "A5", "A6", "A8", "A9", "B1", "B2", "B3", "B4", "B5", "C2", "C3", "D3",
                  "E1", "E2", "E3", "E8")
LABELS = ("E", "N", "U")
MIN_BLOCKS = 3
DRAWS = 2000
SAMPLE_COLUMNS = ["item", "block", "source", "row_id", "candidate_id"]


class AgreementError(RuntimeError):
    """An input that would make the agreement figures wrong."""


# ------------------------------------------------------------------ the sample
def draw_sample(test_ids, pool_ids, practice, seed=RANDOM_SEED):
    """The sample table. `practice` is {ruling code: candidate row ids of the validation split}."""
    need_pool, need_test = BLOCKS * POOL_PER_BLOCK, BLOCKS * (BLOCK_SIZE - POOL_PER_BLOCK)
    if len(pool_ids) != need_pool or len(test_ids) < need_test:
        raise AgreementError(f"need exactly {need_pool} unlabelled pool posts and at least {need_test} test posts")
    rng = np.random.default_rng(seed)
    pool = rng.permutation(sorted(pool_ids))
    test = rng.permutation(sorted(test_ids))[:need_test]
    rows = []
    for block in range(BLOCKS):
        step = BLOCK_SIZE - POOL_PER_BLOCK
        posts = [("pool", "", c) for c in pool[block * POOL_PER_BLOCK:(block + 1) * POOL_PER_BLOCK]]
        posts += [("test", r, "") for r in test[block * step:(block + 1) * step]]
        rows += [(block + 1, *posts[i]) for i in rng.permutation(len(posts))]
    main = [(f"p{i + 1:03d}", *row) for i, row in enumerate(rows)]
    chosen = [rng.choice(sorted(practice[code])) for code in PRACTICE_CODES]
    warm_up = [(f"w{i + 1:02d}", 0, "practice", r, "") for i, r in enumerate(rng.permutation(chosen))]
    return pd.DataFrame(warm_up + main, columns=SAMPLE_COLUMNS)


def check_sample(sample, splits):
    """Refuse a sample whose counted posts could be known or trained on, or whose blocks are uneven."""
    if list(sample.columns) != SAMPLE_COLUMNS or sample["item"].duplicated().any():
        raise AgreementError("the sample's columns or item ids are wrong")
    counted = sample[sample["block"] > 0]
    if counted["block"].value_counts().to_dict() != {b: BLOCK_SIZE for b in range(1, BLOCKS + 1)}:
        raise AgreementError(f"every block must hold {BLOCK_SIZE} posts")
    for source, split in (("test", "test"), ("practice", "validation")):
        ids = sample.loc[sample["source"] == source, "row_id"]
        if ids.duplicated().any() or (ids.map(splits) != split).any():
            raise AgreementError(f"a {source} post is repeated or is not in the {split} split")
    if sample.loc[sample["source"] == "pool", "candidate_id"].duplicated().any():
        raise AgreementError("a pool post is repeated")
    return sample


def read_sample(path=SAMPLE_CSV):
    splits = pd.read_csv(SPLIT_ASSIGNMENTS_CSV, usecols=["row_id", "split"], dtype=str).set_index("row_id")["split"]
    return check_sample(pd.read_csv(path, dtype={"row_id": str, "candidate_id": str}, keep_default_na=False), splits)


def run_sample():
    if SAMPLE_CSV.exists():
        raise AgreementError(f"{SAMPLE_CSV} exists; the sample is drawn once")
    splits = pd.read_csv(SPLIT_ASSIGNMENTS_CSV, usecols=["row_id", "split"], dtype=str).set_index("row_id")["split"]
    labels = pd.read_csv(LABELS_V2_CSV, dtype=str)
    validation = labels[labels["row_id"].map(splits) == "validation"]
    practice = {c: validation.loc[validation["basis"] == c, "row_id"].tolist() for c in PRACTICE_CODES}
    labelled = set(pd.read_csv(POOL_LABELS_CSV, dtype=str)["candidate_id"])
    pool = [c for c in pd.read_csv(POOL_CSV, dtype=str)["candidate_id"] if c not in labelled]
    sample = check_sample(draw_sample(splits[splits == "test"].index.tolist(), pool, practice), splits)
    SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_CSV, index=False)
    print(f"wrote {SAMPLE_CSV.relative_to(REPO_ROOT)}: {len(sample)} posts")


# -------------------------------------------------------------------- the page
def as_script_json(value):
    """JSON that cannot close its own script element."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def rule_codes(text):
    """[code, side, wording] for every coded row of the rules document, in its order."""
    side, found = "", []
    for line in text.splitlines():
        if line.startswith("## "):
            side = {"Extremist": "E", "Not extremist on its own": "N", "Depends on what is said": "D"}.get(line[3:].strip(), "")
        match = re.match(r"^\| ([A-E]\d+|CORE) \| ([^|]+) \|", line)
        if match and side:
            found.append([match.group(1), side, match.group(2).strip()])
    return found


def fill_template(template, data, rules_html):
    for mark, value in (("/*DATA*/null", as_script_json(data)), ("<!--RULES-->", rules_html)):
        if template.count(mark) != 1:
            raise AgreementError(f"the template must hold {mark} exactly once")
        template = template.replace(mark, value)
    return template


def page_data(sample, texts, labels_v2, rules_text):
    """What the page carries. A counted post has its text and nothing the study knows about it."""
    items = [{"id": r["item"], "b": int(r["block"]), "s": r["source"][0], "t": texts[r["row_id"] or r["candidate_id"]]}
             for r in sample[sample["block"] > 0].to_dict("records")]
    known = labels_v2.set_index("row_id")
    practice = [{"id": r["item"], "t": texts[r["row_id"]], "l": known.loc[r["row_id"], "label_v2"][0],
                 "c": known.loc[r["row_id"], "basis"]} for r in sample[sample["block"] == 0].to_dict("records")]
    return {"items": items, "practice": practice, "codes": rule_codes(rules_text), "minBlocks": MIN_BLOCKS}


def run_page():
    import subprocess

    from split_protocol import build_processed_dataset

    sample = read_sample()
    texts = build_processed_dataset().set_index("row_id")["text"].to_dict()
    texts |= pd.read_csv(POOL_CSV, dtype=str, keep_default_na=False).set_index("candidate_id")["text"].to_dict()
    rules_text = RULES_MD.read_text()
    body = rules_text.split("---\n", 2)[2]
    rules_html = subprocess.run(["pandoc", "-f", "markdown", "-t", "html"], input=body, text=True, capture_output=True,
                                check=True).stdout
    data = page_data(sample, texts, pd.read_csv(LABELS_V2_CSV, dtype=str), rules_text)
    PAGE_OUT.parent.mkdir(parents=True, exist_ok=True)
    PAGE_OUT.write_text(fill_template(TEMPLATE.read_text(), data, rules_html))
    print(f"wrote {PAGE_OUT} ({PAGE_OUT.stat().st_size // 1024} KB, {len(data['items'])} posts)")


# -------------------------------------------------------------- the statistics
def coefficients(a, b, categories):
    """Agreement of two label sequences over the given categories, as a dict of point values."""
    a, b, k = np.asarray(a), np.asarray(b), len(categories)
    table = np.array([[np.sum((a == x) & (b == y)) for y in categories] for x in categories], float)
    n = table.sum()
    if n != len(a):
        raise AgreementError("a label outside the categories")
    p, row, col = table / n, table.sum(1) / n, table.sum(0) / n
    observed, chance = np.trace(p), float(row @ col)
    mean = (row + col) / 2
    disagree_by_chance = 1 - (n * 2 * (mean @ mean) - 1) / (2 * n - 1)     # Krippendorff, two values per post
    gwet = (mean * (1 - mean)).sum() / (k - 1)
    out = {
        "raw agreement": observed,
        "Cohen's kappa": (observed - chance) / (1 - chance) if chance < 1 else np.nan,
        "Krippendorff's alpha": 1 - (1 - observed) / disagree_by_chance if disagree_by_chance > 0 else np.nan,
        "Gwet's AC1": (observed - gwet) / (1 - gwet),
        "PABAK": (k * observed - 1) / (k - 1),
    }
    if k == 2:
        out |= {f"agreement on {name}": 2 * p[i, i] / (row[i] + col[i]) if row[i] + col[i] else np.nan
                for i, name in enumerate(("extremist", "not extremist"))}
        out |= {"prevalence index": abs(p[0, 0] - p[1, 1]), "bias index": abs(p[0, 1] - p[1, 0])}
    return out


def with_intervals(a, b, categories, draws=DRAWS, seed=RANDOM_SEED):
    """{statistic: (point, low, high)} with percentile intervals over posts."""
    a, b = np.asarray(a), np.asarray(b)
    point, rng = coefficients(a, b, categories), np.random.default_rng(seed)
    samples = [coefficients(a[i], b[i], categories) for i in rng.integers(0, len(a), (draws, len(a)))]
    return {key: (value, *np.nanpercentile([s[key] for s in samples], [2.5, 97.5])) for key, value in point.items()}


def compare(rows, comparison, posts, a, b, categories=("E", "N"), draws=DRAWS):
    a, b = np.asarray(a), np.asarray(b)
    keep = np.isin(a, categories) & np.isin(b, categories)
    if keep.sum() < 2:
        return
    for name, (point, low, high) in with_intervals(a[keep], b[keep], categories, draws).items():
        rows.append({"comparison": comparison, "posts": posts, "statistic": name, "n": int(keep.sum()), "value": point,
                     "ci_low": low, "ci_high": high})


def read_export(export, sample):
    """One line per post that both annotators labelled, refused on anything that is not a full, equal double labelling."""
    counted = sample[sample["block"] > 0].set_index("item")
    people = export.get("annotators", {})
    if set(people) != {"a1", "a2"}:
        raise AgreementError("the export must hold exactly two annotators, a1 and a2")
    for key, person in people.items():
        labels = person["labels"]
        strange = set(labels) - set(counted.index)
        if strange:
            raise AgreementError(f"{key} labelled {len(strange)} items that are not in the sample")
        for block in person["blocks"]:
            missing = set(counted.index[counted["block"] == block]) - set(labels)
            if missing:
                raise AgreementError(f"{key}: block {block} was submitted with {len(missing)} posts unlabelled")
        if any(v[0] not in LABELS for v in labels.values()):
            raise AgreementError(f"{key}: a label is not one of {LABELS}")
    blocks = sorted(set(people["a1"]["blocks"]) & set(people["a2"]["blocks"]))
    if len(blocks) < MIN_BLOCKS:
        raise AgreementError(f"both annotators must have submitted at least {MIN_BLOCKS} blocks; they share {len(blocks)}")
    table = counted[counted["block"].isin(blocks)].copy()
    for key, person in people.items():
        got = [person["labels"][i] for i in table.index]
        table[key], table[f"{key}_unsure"] = [g[0] for g in got], [int(bool(g[1])) for g in got]
        table[f"{key}_seconds"] = [round(g[2] / 1000, 1) for g in got]
    settled = export.get("settled", {})
    final = []
    for item, a, b in zip(table.index, table["a1"], table["a2"]):
        entry = settled.get(item)
        if a != b and entry and entry.get("final") not in LABELS:
            raise AgreementError(f"{item} was settled with an unknown label")
        final.append(a if a == b else (entry["final"] if entry else ""))
    table["settled"] = final
    table["settled_code"] = [settled.get(i, {}).get("code", "") if a != b else ""
                             for i, a, b in zip(table.index, table["a1"], table["a2"])]
    return table.reset_index()


def agreement_table(labels, labels_v2, draws=DRAWS):
    rows = []
    two = "annotator 1 and annotator 2"
    compare(rows, two, "all", labels["a1"], labels["a2"], draws=draws)
    compare(rows, f"{two}, three labels", "all", labels["a1"], labels["a2"], LABELS, draws)
    for source, title in (("pool", "never labelled before"), ("test", "from the test split")):
        part = labels[labels["source"] == source]
        compare(rows, two, title, part["a1"], part["a2"], draws=draws)
    sure = labels[(labels["a1_unsure"] + labels["a2_unsure"]) == 0]
    compare(rows, two, "neither annotator unsure", sure["a1"], sure["a2"], draws=draws)
    known = labels_v2.set_index("row_id")
    test = labels[labels["source"] == "test"]
    study = test["row_id"].map(known["label_v2"]).str[0].to_numpy()
    fresh = (test["row_id"].map(known["changed"]).astype(int) == 0).to_numpy()
    for column, who in (("a1", "annotator 1"), ("a2", "annotator 2"), ("settled", "settled label")):
        if column == "settled" and (test["settled"] == "").any():
            continue
        compare(rows, f"{who} and the study's label", "from the test split", test[column], study, draws=draws)
        compare(rows, f"{who} and the study's label", "from the test split, label never reviewed jointly",
                test[column].to_numpy()[fresh], study[fresh], draws=draws)
    n = len(labels)
    for name, count in (
        ("marked unreadable by annotator 1", (labels["a1"] == "U").sum()),
        ("marked unreadable by annotator 2", (labels["a2"] == "U").sum()),
        ("labelled extremist by annotator 1", (labels["a1"] == "E").sum()),
        ("labelled extremist by annotator 2", (labels["a2"] == "E").sum()),
        ("labels differ", (labels["a1"] != labels["a2"]).sum()),
        ("differences settled", ((labels["a1"] != labels["a2"]) & (labels["settled"] != "")).sum()),
    ):
        rows.append({"comparison": "counts", "posts": "all", "statistic": name, "n": n, "value": count})
    return pd.DataFrame(rows)


def run_score(path):
    export = json.loads(Path(path).read_text())
    labels = read_export(export, read_sample())
    table = agreement_table(labels, pd.read_csv(LABELS_V2_CSV, dtype=str))
    labels.to_csv(LABELS_CSV, index=False)
    table.to_csv(AGREEMENT_CSV, index=False, float_format="%.6g")
    print(table.round(3).to_string(index=False))
    left = int(((labels["a1"] != labels["a2"]) & (labels["settled"] == "")).sum())
    if left:
        print(f"\n{left} differences are not settled yet; settle them on the page and export again")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sample")
    commands.add_parser("page")
    commands.add_parser("score").add_argument("export")
    args = parser.parse_args(argv)
    try:
        {"sample": run_sample, "page": run_page, "score": lambda: run_score(args.export)}[args.command]()
    except AgreementError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
