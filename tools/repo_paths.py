"""Canonical repository paths and frozen protocol constants.

Every tool imports its paths from here so that a single edit relocates the whole
toolkit, and so that the frozen protocol values (split counts, seed, version
strings) exist in exactly one place rather than being retyped per script.
"""

import os
import re
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent


def find_study_root():
    """The folder holding data/, splits/, results_summary/ and research_loop/.

    In order: the ESA_STUDY_ROOT environment variable; the source checkout this
    file sits in (its parent holds tools/repo_paths.py); otherwise the current
    directory. An installed copy of the toolkit therefore works on whichever
    study folder it is run from, and a checkout behaves as it always has.
    """
    named = os.environ.get("ESA_STUDY_ROOT")
    if named:
        root = Path(named).expanduser().resolve()
        if not root.is_dir():
            raise SystemExit(f"ESA_STUDY_ROOT is not a folder: {root}")
        return root
    checkout = TOOLS_DIR.parent
    if (checkout / "tools" / "repo_paths.py").is_file():
        return checkout
    return Path.cwd().resolve()


REPO_ROOT = find_study_root()

# Data and split artifacts.
DATA_DIR = REPO_ROOT / "data"
DATASET_CSV = DATA_DIR / "dataset.csv"
SPLITS_DIR = REPO_ROOT / "splits"
SPLIT_ASSIGNMENTS_CSV = SPLITS_DIR / "split_assignments.csv"
# The study's labels, one line per row (tools/label_versions.py checks the file).
STUDY_LABELS_CSV = DATA_DIR / "labels" / "labels_v2.csv"

# Word lexicons used to categorize attributions (RQ2) and to find identity
# terms (RQ4). One entry per line, '#' comments, case-insensitive.
LEXICON_DIR = DATA_DIR / "lexicons"
LEXICON_FILES = {
    "slur": LEXICON_DIR / "slurs.txt",
    "extremist_framing": LEXICON_DIR / "extremist_framing.txt",
    "identity_term": LEXICON_DIR / "identity_terms.txt",
}
# A word matched by several lexicons takes the first category in this order.
CATEGORY_PRECEDENCE = ("slur", "extremist_framing", "identity_term")
DEFAULT_CATEGORY = "topical"
CATEGORIES = CATEGORY_PRECEDENCE + (DEFAULT_CATEGORY,)

NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
DOCS_DIR = REPO_ROOT / "docs"

RESULTS_DIR = REPO_ROOT / "results_summary"
FOUNDATION_DIR = RESULTS_DIR / "foundation"
SPLIT_LABEL_DISTRIBUTION_CSV = FOUNDATION_DIR / "split_label_distribution.csv"
DATASET_MANIFEST_JSON = FOUNDATION_DIR / "dataset_manifest.json"

# Cross-technique tables, one file per research question.
RQ_DIR = RESULTS_DIR / "rq"
RQ1_MCNEMAR_PAIRS_CSV = RQ_DIR / "rq1_mcnemar_pairs.csv"
RQ1_ERROR_OVERLAP_CSV = RQ_DIR / "rq1_error_overlap.csv"
RQ1_SHARED_ERRORS_CSV = RQ_DIR / "rq1_shared_errors.csv"
RQ2_CATEGORY_SHARES_CSV = RQ_DIR / "rq2_category_shares.csv"
# Lexicon entries per category, and how many are multi-word phrases that a
# word-level attribution artifact can never match (categorize_attributions.py).
RQ2_LEXICON_COVERAGE_CSV = RQ_DIR / "rq2_lexicon_coverage.csv"
RQ2_WORD_AGREEMENT_CSV = RQ_DIR / "rq2_word_agreement_pairs.csv"
RQ2_SHARED_TOP_WORDS_CSV = RQ_DIR / "rq2_shared_top_words.csv"
RQ2_TOP_WORD_SUPPORT_CSV = RQ_DIR / "rq2_top_word_support.csv"
RQ3_RELIANCE_CSV = RQ_DIR / "rq3_reliance_comparison.csv"
RQ3_STABILITY_CSV = RQ_DIR / "rq3_stability.csv"
RQ4_IDENTITY_FPR_CSV = RQ_DIR / "rq4_identity_fpr.csv"
RQ4_IDENTITY_COUNTERFACTUAL_CSV = RQ_DIR / "rq4_identity_counterfactual.csv"
# Deletion faithfulness of the per-post SHAP attributions (tools/faithfulness.py).
RQ2_FAITHFULNESS_CSV = RQ_DIR / "rq2_faithfulness.csv"
# The same test on the validation split's whole-model run: a sibling table, so the
# test table, its readers and its Holm families are unchanged.
RQ2_FAITHFULNESS_VALIDATION_CSV = RQ_DIR / "rq2_faithfulness_validation.csv"
# Same-post re-aggregation of the per-post attribution files (same_post_stability.py).
RQ2_SAME_POST_SUPPORT_CSV = RQ_DIR / "rq2_same_post_support.csv"
RQ3_SAME_POST_SPLIT_AGREEMENT_CSV = RQ_DIR / "rq3_same_post_split_agreement.csv"
RQ2_SAME_POST_CATEGORY_SHARES_CSV = RQ_DIR / "rq2_same_post_category_shares.csv"
# Rank correlation of RQ2 reliance measures with the RQ4 FPR ratio (rq2_rq4_relation.py).
RQ2_RQ4_RELATION_CSV = RQ_DIR / "rq2_rq4_relation.csv"
RQ2_RQ4_RELATION_INPUTS_CSV = RQ_DIR / "rq2_rq4_relation_inputs.csv"

# Pairs between a technique outside the comparison (best_config.json
# "in_comparison": false) and every technique in it. Kept apart so an audited
# classifier never enters the paper's Holm family or its cross-technique counts.
RQ1_MCNEMAR_PAIRS_OUTSIDE_CSV = RQ_DIR / "rq1_mcnemar_pairs_outside_comparison.csv"
RQ2_WORD_AGREEMENT_OUTSIDE_CSV = RQ_DIR / "rq2_word_agreement_pairs_outside_comparison.csv"

# One text-free report card per technique, written by tools/audit.py report.
REPORT_CARDS_DIR = RQ_DIR / "report_cards"
REPORT_CARD_MD_FILENAME = "{technique}.md"
REPORT_CARD_JSON_FILENAME = "{technique}.json"

# Per-technique files the tools read or write inside results_summary/<TECHNIQUE>/.
ATTRIBUTIONS_SUBDIR = "attributions"
COEFFICIENTS_FILENAME = "coefficients.csv"
RUN_MANIFEST_FILENAME = "run_manifest.json"
IDENTITY_FPR_FILENAME = "identity_fpr_{split}.json"
IDENTITY_FPR_TERMS_FILENAME = "identity_fpr_terms_{split}.csv"
IDENTITY_COUNTERFACTUAL_FILENAME = "identity_counterfactual_{split}.json"
FAITHFULNESS_FILENAME = "faithfulness_{split}.json"

# Probability artifacts (row_id, split, y_true, y_prob) exported by notebooks.
LOOP_DIR = REPO_ROOT / "research_loop"
PROBS_DIR = LOOP_DIR / "probs"


# Untracked downloads: weights, tokenizers and per-post files, one folder per
# technique. Never committed.
EXTERNAL_DIR = REPO_ROOT / "external"

# ---------------------------------------------------------------------------
# Frozen protocol constants
# ---------------------------------------------------------------------------
RANDOM_SEED = 30
DATASET_VERSION = "extremism_dataset_clean_v2"
SPLIT_VERSION = "split_v2_keep_v1_extend_70_15_15_seed30"
# The label version the study dataset carries (data/README.md, "Label versions").
LABEL_VERSION = "v2"

POSITIVE_LABEL = 1
POSITIVE_CLASS_NAME = "EXTREMIST"
NEGATIVE_CLASS_NAME = "NON_EXTREMIST"

# Dataset v2: every row of data/dataset.csv, labelled by label version v2.
PROCESSED_ROW_COUNT = 5098

# Per split: (total, negative, positive) row counts, on v2 labels.
EXPECTED_SPLIT_COUNTS = {
    "train": (3568, 2617, 951),
    "validation": (765, 553, 212),
    "test": (765, 559, 206),
}

# Split v1, which split v2 extends. data/dataset.csv is append-only: its first
# DATASET_V1_RAW_ROWS rows (SPLIT_V1_ROW_COUNT after cleaning) are the dataset
# split v1 was drawn from, stratified on the file's own label column (label
# version v1). Split v2 leaves each of those rows in its v1 split and deals
# only the rows appended later, so split_protocol.py still reproduces v1 from
# that block and these counts, on v1 labels, still check it.
SPLIT_V1_VERSION = "split_v1_stratified_70_15_15_seed30"
DATASET_V1_RAW_ROWS = 3000
SPLIT_V1_ROW_COUNT = 2999
SPLIT_V1_COUNTS = {
    "train": (2099, 1309, 790),
    "validation": (450, 281, 169),
    "test": (450, 280, 170),
}

SPLIT_NAMES = ("train", "validation", "test")

# Stratified 70/15/15 recipe.
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# A technique folder is named <two digits>_<NAME>; anything else under
# results_summary/ (foundation/, rq/) is a shared artifact folder.
TECHNIQUE_DIR_RE = re.compile(r"^\d{2}_")


def technique_dirs(results_dir=None):
    """Return sorted results_summary/ technique folders (NN_NAME), nothing else."""
    results_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    if not results_dir.exists():
        return []
    return sorted(
        d for d in results_dir.iterdir() if d.is_dir() and TECHNIQUE_DIR_RE.match(d.name)
    )


def in_comparison(technique, results_dir=None):
    """Whether a technique takes part in the paper's controlled comparison.

    Read from results_summary/<T>/best_config.json. Only an explicit
    `"in_comparison": false` takes a technique out; a missing file or key
    leaves it in, so a fixture or a half-exported folder is never silently
    dropped from a family.
    """
    import json

    results_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    path = results_dir / technique / "best_config.json"
    if not path.is_file():
        return True
    try:
        with open(path) as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return True
    return not (isinstance(config, dict) and config.get("in_comparison") is False)


def comparison_technique_dirs(results_dir=None):
    """Technique folders in the comparison: the family every Holm correction,
    cross-technique count and rendered doc table is computed over."""
    return [d for d in technique_dirs(results_dir) if in_comparison(d.name, results_dir)]


def outside_comparison_technique_dirs(results_dir=None):
    """Technique folders with `"in_comparison": false` (an audited classifier
    that must not move the paper's numbers)."""
    return [d for d in technique_dirs(results_dir) if not in_comparison(d.name, results_dir)]


def outside_repo_or_under_external(path):
    """Whether `path` may hold files that carry dataset text or are too large for git.

    True for a path outside the repository or under external/. Existing
    folders are compared by identity as well as by name, so another spelling
    of a repository folder (letter case on a case-insensitive volume, a
    symlink) is not a way round.
    """
    import os

    path = Path(path).resolve()

    def within(root):
        root = Path(root).resolve()
        if path == root or root in path.parents:
            return True
        if not root.exists():
            return False
        return any(c.exists() and os.path.samefile(c, root) for c in (path, *path.parents))

    return within(EXTERNAL_DIR) or not within(REPO_ROOT)

# Sensitivity of RQ4 / WP7 to ambiguous identity terms, and identity-lexicon
# gap candidates for WP3; written by tools/identity_sensitivity.py.
RQ4_IDENTITY_FPR_SENSITIVITY_CSV = RQ_DIR / "rq4_identity_fpr_sensitivity.csv"
RQ4_IDENTITY_COUNTERFACTUAL_SENSITIVITY_CSV = RQ_DIR / "rq4_identity_counterfactual_sensitivity.csv"
RQ2_IDENTITY_LEXICON_GAPS_SENSITIVITY_CSV = RQ_DIR / "rq2_identity_lexicon_gaps_sensitivity.csv"
RQ2_IDENTITY_TOP_K_SENSITIVITY_CSV = RQ_DIR / "rq2_identity_top_k_sensitivity.csv"

# WP7b identity-term swap (tools/identity_swap.py). The swap map is
# preregistered in docs/preregistrations/WP7b_identity_swap.md; it is not a
# lexicon and no RQ2/RQ4 tool reads it.
IDENTITY_SWAP_MAP_CSV = LEXICON_DIR / "identity_swap_pairs.csv"
RQ4_IDENTITY_SWAP_CSV = RQ_DIR / "rq4_identity_swap.csv"
RQ4_IDENTITY_SWAP_DIRECTIONS_CSV = RQ_DIR / "rq4_identity_swap_directions.csv"
IDENTITY_SWAP_FILENAME = "identity_swap_{split}.json"

# Post-level bootstrap intervals for the descriptive RQ2/RQ3 numbers and the
# RQ2-RQ4 relation; written by tools/bootstrap_uncertainty.py.
RQ2_BOOTSTRAP_CATEGORY_SHARES_CSV = RQ_DIR / "rq2_bootstrap_category_shares.csv"
RQ2_BOOTSTRAP_SAME_POST_CSV = RQ_DIR / "rq2_bootstrap_same_post.csv"
RQ3_BOOTSTRAP_SPLIT_AGREEMENT_CSV = RQ_DIR / "rq3_bootstrap_split_agreement.csv"
RQ2_RQ4_BOOTSTRAP_RELATION_CSV = RQ_DIR / "rq2_rq4_bootstrap_relation.csv"
RQ2_RQ3_BOOTSTRAP_PAIRED_DIFFERENCES_CSV = RQ_DIR / "rq2_rq3_bootstrap_paired_differences.csv"
