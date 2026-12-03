"""Run the checks a commit must pass, in one command.

    python3 tools/run_checks.py                  # every check; exit 1 if any fails
    python3 tools/run_checks.py --list           # name the checks and exit
    python3 tools/run_checks.py --only tests     # one check (repeatable)

Each check is one of the repository's own tools, or the linter and the test
runner from `requirements-dev.txt`, run as a separate process with the
interpreter that runs this file, from the repository root. A failing
check does not stop the ones after it, so one run reports everything that is
wrong. A check that cannot start (its script is missing, pytest is not
installed) counts as failed: nothing is skipped silently.

The checks read committed files only. No notebook is executed and nothing
under `external/` is needed, so the same command runs in CI
(`.github/workflows/checks.yml`). `run_manifest.py check --all` is not in the
list for that reason: it compares the manifests with the external assets.

`scan_text_leakage.py` reads tracked files only. Stage new files
(`git add -N <path>`) before trusting its verdict on them.
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent


@dataclass(frozen=True)
class Check:
    """One check: a name for `--only`, the arguments after the interpreter, and what it guards."""

    name: str
    args: tuple
    guards: str

    @property
    def script(self):
        """The script the check runs, or None for a `-m module` check."""
        return None if self.args[0] == "-m" else self.args[0]


CHECKS = (
    Check("notebooks", ("tools/check_notebook.py", "--all"), "notebooks against the template"),
    Check("claims", ("tools/check_claims.py",), "the paper draft's numbers against their artifacts"),
    Check("results", ("tools/validate_results_folder.py", "--all"), "result folders: schema and internal consistency"),
    Check("tables", ("tools/render_tables.py", "--check"), "documentation tables against results_summary/"),
    Check("leakage", ("tools/scan_text_leakage.py",), "dataset text, hashes and row ids in committed files"),
    Check("lint", ("-m", "ruff", "check", "tools"), "syntax errors, unused imports and undefined names in tools/"),
    Check("tests", ("-m", "pytest", "tools/tests/", "-q"), "the toolkit's own tests"),
)


@dataclass(frozen=True)
class Outcome:
    check: Check
    passed: bool
    detail: str
    seconds: float


def run_check(check, root, python=sys.executable):
    """Run one check from `root`, streaming its output. Never raises for a check that fails."""
    started = time.monotonic()
    if check.script is not None and not (Path(root) / check.script).is_file():
        return Outcome(check, False, f"{check.script} does not exist", 0.0)
    try:
        code = subprocess.run([python, *check.args], cwd=root).returncode
    except OSError as error:
        return Outcome(check, False, f"could not start: {error}", time.monotonic() - started)
    seconds = time.monotonic() - started
    if code == 0:
        return Outcome(check, True, "", seconds)
    detail = f"exit {code}" if code > 0 else f"killed by signal {-code}"
    return Outcome(check, False, detail, seconds)


def run_checks(checks, root, python=sys.executable, out=sys.stdout):
    """Run every check in order, whatever the earlier ones returned. Returns the outcomes."""
    grouped = os.environ.get("GITHUB_ACTIONS") == "true"
    outcomes = []
    for check in checks:
        print(f"::group::{check.name}" if grouped else f"\n=== {check.name}: {check.guards}", file=out, flush=True)
        outcome = run_check(check, root, python)
        if grouped:
            print("::endgroup::", file=out, flush=True)
        outcomes.append(outcome)
    return outcomes


def summarize(outcomes, out=sys.stdout):
    """Print one line per check and the verdict. Returns the process exit code."""
    width = max((len(o.check.name) for o in outcomes), default=0)
    print("", file=out)
    for outcome in outcomes:
        verdict = "PASS" if outcome.passed else "FAIL"
        note = f"  {outcome.detail}" if outcome.detail else ""
        print(f"{verdict}  {outcome.check.name:<{width}}  {outcome.seconds:6.1f} s{note}", file=out)
    failed = [o.check.name for o in outcomes if not o.passed]
    if not outcomes:
        print("No check was run.", file=out)
        return 1
    if failed:
        print(f"\n{len(failed)} of {len(outcomes)} check(s) failed: {', '.join(failed)}", file=out)
        return 1
    print(f"\nAll {len(outcomes)} check(s) passed.", file=out)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="name the checks and exit")
    parser.add_argument(
        "--only",
        action="append",
        choices=[check.name for check in CHECKS],
        help="run only this check (repeatable); the default is all of them",
    )
    args = parser.parse_args(argv)
    if args.list:
        for check in CHECKS:
            print(f"{check.name:<10} {check.guards}")
        return 0
    chosen = [check for check in CHECKS if not args.only or check.name in args.only]
    return summarize(run_checks(chosen, ROOT))


if __name__ == "__main__":
    sys.exit(main())
