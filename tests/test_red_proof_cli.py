"""The ledger's command line: exit codes, the JSON report, discovery and the prose ratchet.

Every test copies `tests/fixtures/red_proof_ledger/` into `tmp_path`, so the tracked fixture is
never mutated. Child pytest runs inherit `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, because the fixture
uses no plugins.

Each test's proof is a ledger row, one per line:
red_proofs.toml#cli-survived-exits-one,
red_proofs.toml#cli-json-carries-reason,
red_proofs.toml#cli-json-carries-the-output-tail,
red_proofs.toml#cli-json-file-is-written,
red_proofs.toml#cli-json-file-keeps-the-text-report,
red_proofs.toml#cli-check-refuses-an-invalid-ledger,
red_proofs.toml#cli-collect-refuses-a-missing-node,
red_proofs.toml#cli-collect-refuses-a-bare-parametrized-node,
red_proofs.toml#cli-restore-failure-reports-results,
red_proofs.toml#run-restore-error-carries-results,
red_proofs.toml#cli-changed-rechecks-on-base,
red_proofs.toml#cli-broken-on-base-passes,
red_proofs.toml#cli-discover-exits-one-when-nothing-fails,
red_proofs.toml#cli-discover-names-nodes-by-file,
red_proofs.toml#cli-discover-sees-did-not-raise,
red_proofs.toml#cli-discover-skips-red-at-baseline,
red_proofs.toml#cli-discover-reports-mixed-kinds,
red_proofs.toml#cli-discover-reports-other-outcomes,
red_proofs.toml#cli-discover-reports-a-survivor,
red_proofs.toml#cli-discover-keeps-other-lines-to-three-fields,
red_proofs.toml#cli-prose-ratchet-refuses-a-rise,
red_proofs.toml#cli-prose-update-writes-the-baseline,
red_proofs.toml#cli-run-shard-applies-the-split,
red_proofs.toml#cli-shards-numbers-from-one.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.red_proof import run
from scripts.red_proof.classify import Status
from scripts.red_proof.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "red_proof_ledger"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    project = tmp_path / "project"
    shutil.copytree(FIXTURE, project)
    return project


def _paths(root: Path, ledger: str = "red_proofs.toml") -> list[str]:
    return ["--root", str(root), "--ledger", str(root / ledger)]


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run([*GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def test_a_killed_row_exits_zero_and_json_carries_each_field(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "--id", "kills", "--json", *_paths(root)]) == 0
    [report] = json.loads(capsys.readouterr().out)
    assert set(report) == {"row_id", "status", "reason", "seconds"}
    assert (report["row_id"], report["status"]) == ("kills", "killed")
    assert report["reason"] == "every node failed with assertion"
    assert isinstance(report["seconds"], float)


def test_a_survived_row_exits_one(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--id", "survives", *_paths(root)]) == 1
    out = capsys.readouterr().out
    assert "survived" in out and "survives" in out
    assert "summary: total=1 killed=0 survived=1" in out


def test_json_file_keeps_the_text_report_and_a_failing_row_carries_its_output(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report_file = tmp_path / "report.json"
    assert main(["run", "--id", "survives", "--json-file", str(report_file), *_paths(root)]) == 1
    assert "summary: total=1 killed=0 survived=1" in capsys.readouterr().out
    assert report_file.is_file()
    [report] = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["status"] == "survived"
    assert "1 passed" in report.get("output_tail", "")


def test_an_invalid_ledger_exits_two(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", *_paths(root)]) == 0
    ledger = root / "red_proofs.toml"
    text = ledger.read_text(encoding="utf-8").replace("return a + b", "return a * b")
    ledger.write_text(text, encoding="utf-8", newline="\n")
    assert main(["check", *_paths(root)]) == 2
    assert "kills: anchor found 0 times" in capsys.readouterr().out
    ledger.write_text("[[proof]]\nid = 5\n", encoding="utf-8", newline="\n")
    assert main(["check", *_paths(root)]) == 2
    assert main(["run", "--all", *_paths(root)]) == 2


def test_check_collect_refuses_a_node_that_does_not_exist(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = root / "red_proofs.toml"
    text = ledger.read_text(encoding="utf-8").replace("::test_adds", "::test_gone")
    ledger.write_text(text, encoding="utf-8", newline="\n")
    assert main(["check", *_paths(root)]) == 0
    assert main(["check", "--collect", *_paths(root)]) == 2
    assert "test_gone" in capsys.readouterr().out


def test_check_collect_refuses_a_parametrized_test_named_without_its_parameter_id(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checks = root / "checks" / "check_calc.py"
    checks.write_text(
        checks.read_text(encoding="utf-8")
        + "\n\n@pytest.fixture(params=[1, 2])\ndef number(request):\n    return request.param\n"
        + "\n\ndef test_adds_each(number):\n    assert add(number, 0) == number\n",
        encoding="utf-8",
        newline="\n",
    )
    ledger = root / "red_proofs.toml"
    text = ledger.read_text(encoding="utf-8").replace("::test_adds\"", "::test_adds_each\"")
    ledger.write_text(text, encoding="utf-8", newline="\n")
    assert main(["check", *_paths(root)]) == 0
    assert main(["check", "--collect", *_paths(root)]) == 2
    out = capsys.readouterr().out
    assert "kills: checks/check_calc.py::test_adds_each collects only as parametrized nodes" in out
    assert "fix:" in out
    assert "checks/check_calc.py::test_adds_each[1], checks/check_calc.py::test_adds_each[2]" in out
    assert "collected every one" not in out
    text = text.replace("::test_adds_each\"", "::test_adds_each[1]\"")
    ledger.write_text(text, encoding="utf-8", newline="\n")
    assert main(["check", "--collect", *_paths(root)]) == 0


def test_a_restore_failure_prints_the_results_so_far_and_exits_three(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def verdict(row: object, root: Path, env: object) -> tuple[Status, str, str]:
        if getattr(row, "id") == "survives":
            raise run.RestoreError("pkg/calc.py does not match its original SHA-256 after restore")
        return Status.KILLED, "every node failed with assertion", ""

    monkeypatch.setattr(run, "_baseline", lambda *args: (True, "every node passed", ""))
    monkeypatch.setattr(run, "_mutation_verdict", verdict)
    code = main(["run", "--id", "kills", "--id", "survives", "--json", *_paths(root)])
    captured = capsys.readouterr()
    assert code == 3
    assert [r["row_id"] for r in json.loads(captured.out)] == ["kills"]
    assert "does not match its original SHA-256" in captured.err


def test_run_with_shards_runs_each_selected_row_once(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run, "_baseline", lambda *args: (True, "every node passed", ""))
    monkeypatch.setattr(
        run, "_mutation_verdict", lambda *args: (Status.KILLED, "every node failed with assertion", "")
    )
    shards = []
    for shard in ("1/2", "2/2"):
        assert main(["run", "--all", "--shard", shard, "--json", *_paths(root)]) == 0
        shards.append([r["row_id"] for r in json.loads(capsys.readouterr().out)])
    assert all(shards)
    assert sorted(shards[0] + shards[1]) == ["breaks-import", "fixture-error", "kills", "skips", "survives"]


def test_shards_prints_the_shard_numbers_the_selection_needs(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["shards", "--all", *_paths(root)]) == 0
    assert json.loads(capsys.readouterr().out) == [1]


def test_changed_reruns_a_failure_on_base_and_a_broken_on_base_row_passes(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    calc = root / "pkg" / "calc.py"
    text = calc.read_text(encoding="utf-8").replace("def describe(n):\n", "def describe(n):\n    n = n\n")
    calc.write_text(text, encoding="utf-8", newline="\n")
    _git(root, "commit", "-q", "-am", "edit describe")
    assert main(["run", "--changed", base, "--json", *_paths(root)]) == 0
    [report] = json.loads(capsys.readouterr().out)
    assert (report["row_id"], report["status"]) == ("survives", "broken on base")


DRAFT = """\
[[proof]]
id = "{id}"
label = "a draft row"
target = "pkg/calc.py"
symbol = "{symbol}"
find = '{find}'
replace = '{replace}'
tests = ["checks/check_calc.py::test_adds"]
recorded = "2026-11-29"
"""


def _draft(root: Path, **values: str) -> list[str]:
    (root / "draft.toml").write_text(DRAFT.format(**values), encoding="utf-8", newline="\n")
    return _paths(root, "draft.toml")


def test_discover_prints_the_nodes_a_mutation_fails_with_their_time(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RED_PROOF_EXTRA", "seen")
    paths = _draft(root, id="adds", symbol="add", find="return a + b", replace="return a - b")
    assert main(["discover", "--id", "adds", *paths]) == 0
    found = [line.split("\t") for line in capsys.readouterr().out.splitlines()]
    assert [(node, kind) for node, kind, _ in found] == [
        ("checks/check_calc.py::test_adds", "assertion"),
        ("checks/check_calc.py::test_child_env_then_adds", "assertion"),
    ]
    assert all(float(seconds) >= 0 for _, _, seconds in found)
    assert (root / "pkg" / "calc.py").read_bytes() == (FIXTURE / "pkg" / "calc.py").read_bytes()


def test_discover_exits_one_when_no_node_fails(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RED_PROOF_EXTRA", "seen")
    paths = _draft(
        root, id="describes", symbol="describe", find='return f"n={n}"', replace='return f"m={n}"'
    )
    assert main(["discover", "--id", "describes", *paths]) == 1
    assert "no node failed" in capsys.readouterr().out


def test_the_prose_ratchet_refuses_a_rise_and_update_lowers_the_baseline(root: Path) -> None:
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_x.py").write_text('"""Red\x20proof: it failed."""\n', encoding="utf-8")
    baseline = root / "scripts" / "red_proof_prose_baseline.json"
    baseline.parent.mkdir()
    baseline.write_text("{}\n", encoding="utf-8")
    assert main(["prose-ratchet", "--root", str(root)]) == 2
    assert main(["prose-ratchet", "--update", "--root", str(root)]) == 2
    assert json.loads(baseline.read_text(encoding="utf-8")) == {}
    baseline.write_text('{"tests/test_x.py": 3}\n', encoding="utf-8")
    assert main(["prose-ratchet", "--update", "--root", str(root)]) == 0
    assert json.loads(baseline.read_text(encoding="utf-8")) == {"tests/test_x.py": 1}
    assert main(["prose-ratchet", "--root", str(root)]) == 0


GUARD = """\
def checked(n):
    if n < 0:
        raise ValueError(n)
    return n
"""

GUARD_CHECKS = """\
import pytest

from pkg.guard import checked


def test_refuses_a_negative():
    with pytest.raises(ValueError):
        checked(-1)


def test_returns_a_positive():
    assert checked(2) == 2


def test_red_already():
    assert checked(1) == 2
"""

GUARD_DRAFT = """\
[[proof]]
id = "guard"
label = "a draft row over the guard"
target = "pkg/guard.py"
symbol = "checked"
find = '''{find}'''
replace = '''{replace}'''
tests = ["checks/check_guard.py::test_refuses_a_negative"]
recorded = "2026-11-29"
"""


def _guard(root: Path, find: str, replace: str) -> list[str]:
    (root / "pkg" / "guard.py").write_text(GUARD, encoding="utf-8", newline="\n")
    (root / "checks" / "check_guard.py").write_text(GUARD_CHECKS, encoding="utf-8", newline="\n")
    text = GUARD_DRAFT.format(find=find, replace=replace)
    (root / "draft.toml").write_text(text, encoding="utf-8", newline="\n")
    return _paths(root, "draft.toml")


def test_discover_reports_a_did_not_raise_and_skips_a_node_red_at_baseline(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _guard(root, find="if n < 0:", replace="if n < -5:")
    assert main(["discover", "--id", "guard", *paths]) == 0
    captured = capsys.readouterr()
    found = [line.split("\t") for line in captured.out.splitlines()]
    assert [(node, kind) for node, kind, _ in found] == [
        ("checks/check_guard.py::test_refuses_a_negative", "did-not-raise")
    ]
    assert "red at baseline: checks/check_guard.py::test_red_already" in captured.err
    assert "mixed" not in captured.err


def test_discover_says_when_a_row_kills_with_both_kinds(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _guard(
        root, find="    if n < 0:\n        raise ValueError(n)\n    return n\n", replace="    return n + 1\n"
    )
    assert main(["discover", "--id", "guard", *paths]) == 0
    captured = capsys.readouterr()
    kinds = sorted(line.split("\t")[1] for line in captured.out.splitlines())
    assert kinds == ["assertion", "did-not-raise"]
    assert "mixed kinds" in captured.err


def test_discover_reports_what_happened_to_nodes_that_were_not_killed(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _guard(root, find="raise ValueError(n)", replace="raise KeyError(n)")
    assert main(["discover", "--id", "guard", *paths]) == 1
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "guard: no node failed with an assertion or did-not-raise under the mutation"
    ]
    err = captured.err.splitlines()
    assert "other: checks/check_guard.py::test_refuses_a_negative\tfailure\tKeyError: -1" in err
    assert "passed under mutation: checks/check_guard.py::test_returns_a_positive" in err
    assert not [line for line in err if "test_red_already" in line and not line.startswith("red at baseline")]


def test_discover_keeps_a_tab_in_a_message_out_of_the_other_line(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _guard(root, find="raise ValueError(n)", replace='raise RuntimeError("tab\\there")')
    assert main(["discover", "--id", "guard", *paths]) == 1
    err = capsys.readouterr().err.splitlines()
    assert "other: checks/check_guard.py::test_refuses_a_negative\tfailure\tRuntimeError: tab here" in err
