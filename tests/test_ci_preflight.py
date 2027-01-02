"""Regression tests for the diff-based preflight and required Actions verdict."""

import json
from pathlib import Path
import subprocess

import pytest

import yaml

from recall.rule_scope import RULE_SCOPE_MAX_CHARS
from tests.test_contract_commands import _module

preflight = _module("contract_preflight")
gate = _module("contract_merge_gate")


@pytest.mark.usefixtures("_isolated_git")
def test_preflight_routes_removed_and_untracked_paths(tmp_path, capsys):
    """red_proofs.toml#contract-preflight-keeps-deleted-and-untracked-paths"""
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "--quiet")
    tracked = tmp_path / "recall_mcp" / "indexing.py"
    tracked.parent.mkdir()
    tracked.write_text("pass\n", encoding="utf-8")
    git("add", "--", "recall_mcp/indexing.py")
    git("-c", "user.name=CI proof", "-c", "user.email=ci@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "base")
    tracked.unlink()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "ENVIRONMENT_GENERATED.md").touch()
    (tmp_path / "recall").mkdir()
    (tmp_path / "recall" / "security_policy.py").touch()
    (tmp_path / "unrelated.bin").touch()

    assert preflight.main(["--base", "HEAD", "--plan"], tmp_path) == 0
    selected = capsys.readouterr().out.splitlines()
    assert "tests/test_mcp_concurrency.py::test_every_tool_is_async" in selected
    assert "tests/test_settings.py::test_generated_environment_reference_comes_from_the_schema" in selected
    assert (
        "tests/test_assistant_erasure_names.py::test_a_caller_the_policy_keeps_from_the_other_memory_is_not_told_of_it"
        in selected
    )
    assert (
        "tests/test_assistant_erasure_names.py::test_only_a_caller_who_may_erase_the_stored_memory_is_told_its_address"
        in selected
    )
    assert "tests/test_exact_address_erasure.py::test_exact_erasure_sends_authorized_addresses_to_cleanup" in selected
    assert "tests/test_exact_address_erasure.py::test_exact_erasure_policy_refusal_leaves_data_unchanged" in selected
    assert "tests/test_assistant_erasure_names.py::test_memo_file_erasure_respects_its_full_path_policy" in selected
    assert not any("test_schema_migrations" in test for test in selected)
    assert len(selected) == len(set(selected))


def test_preflight_fails_when_a_selected_contract_skips(tmp_path, capsys):
    """red_proofs.toml#contract-preflight-refuses-skipped-contract"""
    (tmp_path / "test_example.py").write_text(
        "import pytest\n@pytest.mark.skip(reason='missing fixture')\ndef test_required():\n    pass\n",
        encoding="utf-8",
    )
    assert preflight.run_tests(tmp_path, ["test_example.py::test_required"]) == 1
    assert "test_required" in capsys.readouterr().err


def test_gate_rejects_non_green_required_jobs_if_details_are_unavailable(tmp_path, monkeypatch):
    """red_proofs.toml#contract-merge-gate-fails-without-step-details"""
    summary = tmp_path / "summary.md"
    workflow = tmp_path / "ci.yml"
    workflow.write_text("\njobs:\n  targeted-preflight:\n  test:\n  docs:\n  typecheck:\n", encoding="utf-8")
    monkeypatch.setattr(gate, "WORKFLOW", workflow)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
    monkeypatch.setenv("GITHUB_RUN_ID", "24")
    monkeypatch.setenv("REQUIRED_JOBS", json.dumps({
        "targeted-preflight": {"result": "failure"},
        "test": {"result": "cancelled"},
        "docs": {"result": "skipped"},
        "typecheck": {"result": "success"},
    }))

    def unavailable():
        raise subprocess.TimeoutExpired("gh", 15)

    monkeypatch.setattr(gate, "attempt_jobs", unavailable)
    assert gate.main() == 1
    text = summary.read_text(encoding="utf-8")
    assert "`targeted-preflight` (failure)" in text
    assert "`test` (cancelled)" in text
    assert "`docs` (skipped)" in text
    assert "`typecheck`" not in text
    assert "https://github.com/owner/project/actions/runs/24" in text

    workflow.write_text("\njobs:\n  typecheck:\n", encoding="utf-8")
    monkeypatch.setenv("REQUIRED_JOBS", '{"typecheck":{"result":"success"}}')
    assert gate.main() == 0
    assert "All required jobs passed." in summary.read_text(encoding="utf-8")


def test_gate_rejects_a_job_dropped_from_its_needs(tmp_path, monkeypatch):
    """red_proofs.toml#contract-merge-gate-refuses-an-ungated-job"""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
    job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["merge-gate"]
    green = {name: {"result": "success"} for name in job["needs"]}
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
    monkeypatch.setenv("GITHUB_RUN_ID", "24")
    monkeypatch.setattr(gate, "attempt_jobs", list)

    monkeypatch.setenv("REQUIRED_JOBS", json.dumps(green))
    assert gate.main() == 0
    del green["test"]
    monkeypatch.setenv("REQUIRED_JOBS", json.dumps(green))
    assert gate.main() == 1
    assert "`test` (missing from needs)" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_gate_step_ignores_modules_beside_the_script():
    """A `scripts/json.py` would otherwise replace the standard module the verdict is read with."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["merge-gate"]["steps"]
    assert steps[-1]["run"].split() == ["python3", "-I", "scripts/contract_merge_gate.py"]


def test_gate_summary_links_the_first_failed_step():
    """red_proofs.toml#contract-merge-gate-links-first-failed-step"""
    available = [
        {"id": 31, "name": "Targeted contract preflight", "conclusion": "failure", "steps": [
            {"name": "Install", "conclusion": "success"},
            {"name": "Run selected contract tests", "conclusion": "failure"},
            {"name": "Upload postmortem", "conclusion": "failure"},
        ]},
        {"id": 32, "name": "typecheck", "conclusion": "success", "steps": []},
    ]
    text = gate.render({"targeted-preflight": "failure"}, available, "https://github.com/o/r/actions/runs/2")
    assert "Run selected contract tests. [Job log](https://github.com/o/r/actions/runs/2/job/31)" in text
    assert "Upload postmortem" not in text and "`typecheck`" not in text


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        pytest.param("none", "", id="valid"),
        pytest.param("padded-scope", "", id="padded-scope"),
        pytest.param("scope", "it opens with an exception", id="scope"),
        pytest.param("paths", "paths must match the candidate diff", id="paths"),
        pytest.param(
            "path-missing", 'candidate diff; missing from the brief: "old.py".', id="path-missing",
        ),
        pytest.param("path-extra", 'candidate diff; not in the diff: "other.py".', id="path-extra"),
        pytest.param(
            "paths-many",
            "not in the diff: " + ", ".join(f'"extra{n:02}.py"' for n in range(10)) + " and 2 more.",
            id="paths-many",
        ),
        pytest.param("path-control", r'not in the diff: "a\u001b[2J\nb.py".', id="path-control"),
        pytest.param("head", "head does not match the candidate commit", id="head"),
        pytest.param("head-values", 'expected "{head}", the brief has "{base}".', id="head-values"),
        pytest.param("head-long", 'the brief has "' + "a" * 79 + "...", id="head-long"),
        pytest.param("evidence", "each check needs observed evidence", id="evidence"),
        pytest.param("dirty", "verify a committed candidate in a clean checkout", id="dirty"),
        pytest.param(
            "hidden-untracked", "verify a committed candidate in a clean checkout",
            id="hidden-untracked",
        ),
    ],
)
@pytest.mark.usefixtures("_isolated_git")
def test_first_pr_checks_the_implementer_brief_against_git(tmp_path, capsys, change, diagnostic):
    """red_proofs.toml#contract-preflight-verifies-implementer-brief
    red_proofs.toml#contract-preflight-normalizes-implementer-brief-scope
    red_proofs.toml#contract-preflight-refuses-hidden-untracked-files
    red_proofs.toml#contract-preflight-refuses-a-missing-brief-path
    red_proofs.toml#contract-preflight-refuses-an-extra-brief-path
    red_proofs.toml#contract-preflight-names-wrong-brief-paths
    red_proofs.toml#contract-preflight-limits-listed-brief-paths
    red_proofs.toml#contract-preflight-escapes-brief-paths
    red_proofs.toml#contract-preflight-shows-expected-brief-head
    red_proofs.toml#contract-preflight-marks-a-cut-brief-head
    """
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI proof", "-c", "user.email=ci@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            cwd=repo, stderr=subprocess.PIPE, text=True,
        ).strip()

    git("init", "--quiet")
    (repo / "old.py").write_text("moved = True\n", encoding="utf-8")
    git("add", "--", "old.py")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    git("mv", "old.py", "new.py")
    (repo / "route.py").write_text("pass\n", encoding="utf-8")
    git("add", "--", "route.py")
    git("commit", "-qm", "change")
    brief = {
        "scope": "Applies to a refusal before a durable write.",
        "invariant": "A refused write can be retried.",
        "head": git("rev-parse", "HEAD"),
        "paths": ["new.py", "old.py", "route.py"],
        "checks": [{"check": "Refuse and retry through the tool.", "evidence": "Regression passed."}],
    }
    if change == "scope":
        brief["scope"] = "Except when the store is read only."
    elif change == "padded-scope":
        brief["scope"] = f" {'x' * RULE_SCOPE_MAX_CHARS} "
    elif change == "paths":
        brief["paths"] = ["other.py"]
    elif change == "path-missing":
        brief["paths"].remove("old.py")
    elif change == "path-extra":
        brief["paths"].append("other.py")
    elif change == "paths-many":
        brief["paths"] += [f"extra{n:02}.py" for n in range(12)]
    elif change == "path-control":
        brief["paths"].append("a\x1b[2J\nb.py")
    elif change in ("head", "head-values"):
        brief["head"] = base
    elif change == "head-long":
        brief["head"] = "a" * 100
    elif change == "evidence":
        brief["checks"][0]["evidence"] = ""
    elif change == "dirty":
        (repo / "route.py").write_text("pass\npass\n", encoding="utf-8")
    elif change == "hidden-untracked":
        git("config", "--file", str(repo / ".git" / "config"), "status.showUntrackedFiles", "no")
        (repo / "untracked.txt").write_text("local file\n", encoding="utf-8")
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    code = preflight.main(["--base", base, "--plan", "--implementer-brief", str(path)], repo)
    assert code == (2 if diagnostic else 0)
    expected = diagnostic.replace("{head}", git("rev-parse", "HEAD")).replace("{base}", base)
    assert expected in capsys.readouterr().err


def _problem_with(tmp_path, field, value):
    """What the check says of a brief that is complete except for `value` in `field`."""
    brief = {
        "scope": "Applies to a refusal before a durable write.",
        "invariant": "A refused write can be retried.",
        "checks": [
            {"check": "Refuse through the tool.", "evidence": "3 passed"},
            {"check": "Retry through the tool.", "evidence": "1 passed"},
        ],
        "head": "candidate",
        "paths": ["route.py"],
    }
    (brief if field in brief else brief["checks"][1])[field] = value
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True, capture_output=True)
    return preflight.brief_problem(repo, path, "candidate", {"route.py"})


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        pytest.param("scope", "*", "scope: say where the invariant applies", id="scope-star"),
        pytest.param("invariant", "x", "the invariant is missing or only an empty phrase", id="lone-letter"),
        pytest.param("check", "TBD", 'check 2 has no "check" text', id="check-tbd"),
        pytest.param("evidence", "TODO", 'check 2 has no "evidence" text', id="todo"),
        pytest.param("evidence", " Not  run. ", 'check 2 has no "evidence" text', id="not-run"),
        pytest.param("evidence", "n/a", 'check 2 has no "evidence" text', id="not-applicable"),
        pytest.param("evidence", ".", 'check 2 has no "evidence" text', id="punctuation"),
    ],
)
@pytest.mark.usefixtures("_isolated_git")
def test_brief_refuses_an_empty_phrase(tmp_path, field, value, diagnostic):
    """red_proofs.toml#contract-preflight-refuses-empty-brief-phrases
    red_proofs.toml#contract-preflight-refuses-bare-punctuation-in-a-brief
    red_proofs.toml#contract-preflight-refuses-a-lone-letter-in-a-brief
    """
    problem = _problem_with(tmp_path, field, value)
    assert problem is not None and diagnostic in problem


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("evidence", "OK", id="ok"),
        pytest.param("evidence", "0", id="digit"),
        pytest.param("evidence", "5 passed, 1 not run on Windows", id="mentions-not-run"),
        pytest.param("evidence", "The TODO is refused.", id="mentions-todo"),
        pytest.param("invariant", "Retry works.", id="short-invariant"),
        pytest.param("scope", "recall/*", id="scope-glob"),
    ],
)
@pytest.mark.usefixtures("_isolated_git")
def test_brief_accepts_short_honest_text(tmp_path, field, value):
    """red_proofs.toml#contract-preflight-keeps-short-evidence
    red_proofs.toml#contract-preflight-matches-empty-phrases-whole
    """
    assert _problem_with(tmp_path, field, value) is None
