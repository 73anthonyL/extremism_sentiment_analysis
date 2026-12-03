"""run_checks.py must report every failure and never pass a check it did not run.

The tests drive it with small stand-in scripts in a temporary folder. The real
check list is only inspected, never run: running it from here would start the
test suite inside itself.
"""

import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import run_checks
from run_checks import Check


def script(root, name, body):
    path = root / name
    path.write_text(body)
    return name


def run(checks, root):
    out = io.StringIO()
    outcomes = run_checks.run_checks(checks, root, out=out)
    code = run_checks.summarize(outcomes, out=out)
    return code, outcomes, out.getvalue()


def test_all_passing_checks_exit_zero(tmp_path):
    checks = [Check("a", (script(tmp_path, "a.py", "print('fine')\n"),), "a"),
              Check("b", (script(tmp_path, "b.py", ""),), "b")]
    code, outcomes, text = run(checks, tmp_path)
    assert code == 0
    assert [o.passed for o in outcomes] == [True, True]
    assert "All 2 check(s) passed." in text


def test_a_failing_check_fails_the_run_and_does_not_stop_the_later_ones(tmp_path):
    checks = [
        Check("first", (script(tmp_path, "first.py", ""),), "first"),
        Check("broken", (script(tmp_path, "broken.py", "import sys\nsys.exit(3)\n"),), "broken"),
        Check("last", (script(tmp_path, "last.py", "open('ran_last', 'w').close()\n"),), "last"),
    ]
    code, outcomes, text = run(checks, tmp_path)
    assert code == 1
    assert [o.passed for o in outcomes] == [True, False, True]
    assert (tmp_path / "ran_last").exists(), "the check after the failure was not run"
    assert "1 of 3 check(s) failed: broken" in text
    assert "exit 3" in text


def test_every_failure_is_named(tmp_path):
    checks = [Check(name, (script(tmp_path, f"{name}.py", "raise SystemExit(1)\n"),), name) for name in ("x", "y")]
    code, _, text = run(checks, tmp_path)
    assert code == 1
    assert "2 of 2 check(s) failed: x, y" in text


def test_a_missing_script_is_a_failure_not_a_skip(tmp_path):
    code, outcomes, text = run([Check("gone", ("tools/not_there.py",), "gone")], tmp_path)
    assert code == 1
    assert not outcomes[0].passed
    assert "does not exist" in text


def test_a_module_that_is_not_installed_is_a_failure(tmp_path):
    code, outcomes, _ = run([Check("module", ("-m", "no_such_module_for_run_checks"), "module")], tmp_path)
    assert code == 1
    assert not outcomes[0].passed


def test_an_interpreter_that_cannot_start_is_a_failure(tmp_path):
    name = script(tmp_path, "ok.py", "")
    outcome = run_checks.run_check(Check("ok", (name,), "ok"), tmp_path, python=str(tmp_path / "no_python"))
    assert not outcome.passed
    assert "could not start" in outcome.detail


def test_a_check_killed_by_a_signal_is_a_failure(tmp_path):
    body = "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n"
    code, outcomes, text = run([Check("killed", (script(tmp_path, "killed.py", body),), "killed")], tmp_path)
    assert code == 1
    assert "killed by signal" in outcomes[0].detail


def test_running_nothing_is_not_a_pass(tmp_path):
    code, _, text = run([], tmp_path)
    assert code == 1
    assert "No check was run." in text


def test_checks_run_from_the_given_root(tmp_path):
    body = "from pathlib import Path\nPath('where.txt').write_text(str(Path.cwd().resolve()))\n"
    run([Check("cwd", (script(tmp_path, "cwd.py", body),), "cwd")], tmp_path)
    assert (tmp_path / "where.txt").read_text() == str(tmp_path.resolve())


def test_github_actions_output_is_grouped(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    _, _, text = run([Check("a", (script(tmp_path, "a.py", ""),), "a")], tmp_path)
    assert "::group::a" in text and "::endgroup::" in text


def test_only_rejects_an_unknown_check():
    with pytest.raises(SystemExit) as error:
        run_checks.main(["--only", "no-such-check"])
    assert error.value.code == 2


def test_list_names_every_check_without_running_one(capsys):
    assert run_checks.main(["--list"]) == 0
    listed = capsys.readouterr().out
    for check in run_checks.CHECKS:
        assert check.name in listed


def test_every_listed_script_exists():
    names = [check.name for check in run_checks.CHECKS]
    assert len(names) == len(set(names))
    for check in run_checks.CHECKS:
        if check.script is not None:
            assert (REPO_ROOT / check.script).is_file(), check.script


def documented_commands(text, heading):
    """The `python3 ...` commands of the first code block after `heading`, comments stripped."""
    block = text.split(heading, 1)[1].split("```bash", 1)[1].split("```", 1)[0]
    return [re.sub(r"\s+#.*$", "", line).strip() for line in block.splitlines() if line.startswith("python3 ")]


def test_the_list_covers_the_commands_the_framework_guide_documents():
    """A check added to the guide's "Before committing" block must be added here too."""
    documented = documented_commands((REPO_ROOT / "docs" / "FRAMEWORK.md").read_text(), "### Before committing")
    assert documented, "the guide's block was not found"
    run_here = {"python3 " + " ".join(check.args) for check in run_checks.CHECKS}
    assert set(documented) <= run_here, sorted(set(documented) - run_here)


def test_ci_pins_agree_with_the_lock_files():
    """requirements-ci.txt is a subset of the pinned environment, not a second set of versions."""
    def pins(name):
        lines = (REPO_ROOT / name).read_text().splitlines()
        return dict(line.strip().split("==") for line in lines if re.match(r"^[A-Za-z0-9_.-]+==\S+$", line.strip()))

    ci = pins("requirements-ci.txt")
    locked = {**pins("requirements-lock.txt"), **pins("requirements-dev.txt")}
    assert ci, "requirements-ci.txt pins nothing"
    assert {name: locked.get(name) for name in ci} == ci


def test_the_workflow_runs_this_command():
    workflow = (REPO_ROOT / ".github" / "workflows" / "checks.yml").read_text()
    assert "tools/run_checks.py" in workflow
    assert "requirements-ci.txt" in workflow


def lint(path):
    """Run the lint check's linter on one file with the repository's configuration."""
    pytest.importorskip("ruff")
    command = [sys.executable, "-m", "ruff", "check", "--no-cache", "--config", str(REPO_ROOT / "pyproject.toml"), str(path)]
    return subprocess.run(command, capture_output=True, text=True)


@pytest.mark.parametrize("body, rule", [
    ("import json\n", "F401"),                       # an import nothing uses
    ("def f():\n    return undefined_name\n", "F821"),  # a name nothing defines
    ("def f(:\n", "invalid-syntax"),                  # a file that does not parse
])
def test_the_lint_configuration_refuses_dead_and_broken_code(tmp_path, body, rule):
    path = tmp_path / "module.py"
    path.write_text(body)
    result = lint(path)
    assert result.returncode != 0
    assert rule in result.stdout


def test_the_lint_configuration_passes_clean_code(tmp_path):
    path = tmp_path / "module.py"
    path.write_text("import json\n\nprint(json.dumps({}))\n")
    assert lint(path).returncode == 0
