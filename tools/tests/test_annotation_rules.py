"""docs/annotation_rules/rules.md must say what the annotators ruled: every case, on the right side."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from repo_paths import DATA_DIR, DOCS_DIR

RULES = DOCS_DIR / "annotation_rules" / "rules.md"
RULINGS = json.loads((DATA_DIR / "labels" / "case_rulings_v1.json").read_text())
CODE = re.compile(r"^\| ([A-E]\d+|CORE) \|")


def placements(text):
    """{code: set of tables it is listed in}; tables named by the section heading above them."""
    found, section = {}, ""
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        match = CODE.match(line)
        if match:
            found.setdefault(match.group(1), []).append(section)
    return found


def problems(text):
    """Every case whose place in the document is not its ruling. D1, D2 and D4 are principles stated in prose."""
    want = {"E": "Extremist", "N": "Not extremist on its own", "split": "Depends on what is said"}
    found, wrong = placements(text), []
    for code, case in RULINGS["cases"].items():
        if code in ("F1", "F2", "D4"):
            if f"({code})" not in text:
                wrong.append(f"{code} is not mentioned")
            continue
        # D1's basis is its one exception, which is non-extremist; its title ruling is the principle.
        section = want["N"] if code == "D1" else want[case["ruling"]]
        if found.get(code) != [section]:
            wrong.append(f"{code} is under {found.get(code)}, ruled {section}")
    if found.get("CORE") != ["Extremist"]:
        wrong.append("the core rule is missing")
    return wrong


def test_every_ruling_is_in_the_document_on_the_side_it_was_ruled():
    assert problems(RULES.read_text()) == []


@pytest.mark.parametrize("old, new", [
    ("| D3 |", "| D9 |"),                                   # a case dropped
    ("| B5 | insults", "| A3 | insults"),                   # an extremist case listed as harmless
    ("(D4)", ""),                                           # a principle left out
    ("| C5 | Violence", "| C4 | Violence"),                 # a split case replaced by another
])
def test_a_document_that_disagrees_with_the_rulings_is_caught(old, new):
    text = RULES.read_text()
    assert old in text
    assert problems(text.replace(old, new))


def test_the_pdf_is_built_from_this_text():
    """The committed PDF is not older than an edit of the rules: its recorded source hash matches."""
    import hashlib

    recorded = (RULES.parent / "rules.pdf.source").read_text().split()[0]
    assert recorded == hashlib.sha256(RULES.read_bytes()).hexdigest(), "run docs/annotation_rules/build.sh"
