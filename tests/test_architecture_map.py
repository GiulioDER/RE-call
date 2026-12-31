"""Tests for `tools/architecture_map.py`.

The committed map is a CI contract (`--check` in the architecture job), so what it depends on
decides which PRs have to regenerate it. It must change when the import graph changes and must not
change otherwise: a map that hashed source bytes went stale on every code PR and made any two open
code PRs conflict on its fingerprint line.

grimp is in the `analysis` extra only, so these run in CI's architecture job, which installs it.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("grimp")

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
_SPEC = importlib.util.spec_from_file_location(
    "architecture_map", _TOOLS_DIR / "architecture_map.py"
)
assert _SPEC is not None and _SPEC.loader is not None
architecture_map = importlib.util.module_from_spec(_SPEC)
sys.modules["architecture_map"] = architecture_map
_SPEC.loader.exec_module(architecture_map)


def _make_packages(root: Path, prefix: str) -> tuple[str, str]:
    first, second = f"{prefix}_a", f"{prefix}_b"
    for name in (first, second):
        (root / name).mkdir()
        (root / name / "__init__.py").write_text("", encoding="utf-8")
    (root / first / "core.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / second / "user.py").write_text("VALUE = 2\n", encoding="utf-8")
    return first, second


def test_a_source_edit_that_changes_no_import_leaves_the_map_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invariant: the map depends on the import graph only, not on source bytes.

    Red proof: restoring the line `284b10ce9` rendered in `build_map`, a `Source tree fingerprint`
    sha256 over every scanned file's bytes, made this fail on the equality assertion, because the
    appended comment changed that line. (The old `build_map` took no `packages` argument, so it
    was restored into the new signature rather than run as it stood.)
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    packages = _make_packages(tmp_path, "archmap_bytes")
    before = architecture_map.build_map(packages)

    core = tmp_path / packages[0] / "core.py"
    core.write_text(core.read_text(encoding="utf-8") + "\n# a comment, no import\n", encoding="utf-8")

    assert architecture_map.build_map(packages) == before


def test_a_new_cross_package_import_changes_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invariant: a new import edge still makes the committed map stale.

    This is the guarantee the check exists for, and the one dropping the byte hash must not lose.
    Red proof: deleting the `lines.extend(...)` that renders the cross package edge table in
    `build_map` made this fail on the row assertion.
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    first, second = _make_packages(tmp_path, "archmap_edges")
    before = architecture_map.build_map((first, second))

    (tmp_path / second / "user.py").write_text(
        f"from {first}.core import VALUE\n", encoding="utf-8"
    )
    after = architecture_map.build_map((first, second))

    assert after != before
    assert f"| `{second}.user` | `{first}.core` |" in after


def test_check_missing_map_preserves_legacy_usage(tmp_path: Path) -> None:
    """Cites red_proofs.toml#architecture-map-preserves-missing-output-usage."""
    missing = tmp_path / "missing-map.md"
    result = subprocess.run(
        [sys.executable, "-E", "-B", str(_TOOLS_DIR / "architecture_map.py"), "--check", "--output", str(missing)],
        cwd=_TOOLS_DIR.parent, check=False, capture_output=True, encoding="utf-8",
        env={**os.environ, "COLUMNS": "80"},
    )

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr == (
        "usage: architecture_map.py [-h] [--check] [--output OUTPUT]\n"
        f"architecture_map.py: error: architecture map does not exist: {missing}\n"
    )
    assert not missing.exists()


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.test",
         "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={repo / 'no-hooks'}", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def _commit(repo: Path, files: dict[str, str]) -> str:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "--", *files)
    _git(repo, "commit", "-qm", "Architecture fixture")
    return _git(repo, "rev-parse", "HEAD")


def _layer_config(target_rank: str) -> str:
    return f'''reviewed_imports = ["recall.service -> recall.store"]

[layers]
"-1" = ["recall"]
"0" = ["recall.old", "recall.store"]
"1" = ["recall.service"]
"2" = ["recall.high"]
"{target_rank}" = ["recall.policy_target"]

[layer_names."-1"]
name = "Facade"
description = "Facade exports"

[layer_names."0"]
name = "Storage"
description = "Storage primitives"

[layer_names."1"]
name = "Services"
description = "Service entry points"

[layer_names."2"]
name = "High"
description = "Top level work"

[layer_names."{target_rank}"]
name = "Policy target"
description = "A dependency with an independently changing layer"
'''


@pytest.fixture
def comparison_repo(tmp_path: Path) -> tuple[Path, str, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-qb", "main")
    base = _commit(repo, {
        **{f"{package}/__init__.py": "" for package in architecture_map.ROOT_PACKAGES},
        "recall/__init__.py": (
            'raise RuntimeError("Git snapshot source was imported")\n'
            '_LAZY_EXPORTS: dict[str, str] = {"Storage": "recall.store"}\n'
            '__all__ = sorted(["Storage"])\n'
        ),
        "recall/service.py": "import recall.old\nimport recall.policy_target\n",
        "recall/store.py": "class Storage: pass\n",
        "recall/old.py": "",
        "recall/high.py": "",
        "recall/policy_target.py": "",
        "recall_mcp/entry.py": "import recall.service\n",
        "docs/architecture_layers.toml": _layer_config("0.5"),
        "docs/feature_map.toml": (
            '[[feature]]\nid = "surface"\nname = "Test surface"\n'
            'modules = ["recall_mcp/entry.py#entry"]\nverify = "docs/verify/surface.md"\n'
        ),
        "docs/ARCHITECTURE_MAP_GENERATED.md": "committed map\n",
    })
    _git(repo, "branch", "feature")
    main = _commit(repo, {"recall/service.py": "import recall.high\nimport recall.policy_target\n"})
    _git(repo, "switch", "-q", "feature")
    head = _commit(repo, {
        "recall/service.py": (
            "from recall import Storage\n"
            "import recall.policy_target\n"
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    import recall.high\n"
        ),
        "docs/architecture_layers.toml": _layer_config("1.5"),
    })
    _git(repo, "switch", "-q", "main")
    (repo / "recall" / "service.py").write_text("dirty syntax !\n", encoding="utf-8")
    tools = repo / "tools"
    tools.mkdir()
    for name in ("architecture_map.py", "architecture_compare.py", "feature_map.py"):
        shutil.copyfile(_TOOLS_DIR / name, tools / name)
    return repo, base, main, head


def _compare(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-E", "tools/architecture_map.py", "--compare", *args],
        cwd=repo, check=False, capture_output=True, encoding="utf-8",
    )


def test_compare_disables_git_transports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#architecture-compare-disables-git-transports."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    architecture_compare = importlib.import_module("architecture_compare")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")

    def run_git(
        args: list[str], *, env: dict[str, str], **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        assert env["GIT_ALLOW_PROTOCOL"] == ""
        return subprocess.CompletedProcess(args, 0, stdout=b"main\n")

    monkeypatch.setattr(architecture_compare.subprocess, "run", run_git)
    assert architecture_compare._git(tmp_path, "symbolic-ref", "--short", "HEAD") == b"main\n"


@pytest.mark.parametrize("installed", [True, False], ids=["configured", "missing"])
def test_compare_selects_windows_git_from_installation_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: bool,
) -> None:
    """Cites red_proofs.toml#architecture-compare-selects-windows-git."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    compare = importlib.import_module("architecture_compare")
    caller = tmp_path / "caller"
    caller.mkdir()
    checkout = tmp_path / "checkout"
    install = tmp_path / "installation"
    path_entries = ["", "relative", str(caller), str(checkout / "tools")]
    if installed:
        path_entries.append(str(install))
    monkeypatch.chdir(caller)
    monkeypatch.setenv("PATH", os.pathsep.join(path_entries))
    command = ["symbolic-ref", "--short", "HEAD"]
    launches: list[list[str]] = []

    def run_git(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        launches.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=b"main\n")

    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "platform", "win32")
        scoped.setattr(Path, "is_file", lambda path: path.name == "git.exe")
        scoped.setattr(compare.subprocess, "run", run_git)
        try:
            outcome = compare._git(checkout, *command)
        except compare.ComparisonError as exc:
            outcome = str(exc)

    if installed:
        assert launches == [[str(install.resolve() / "git.exe"), *command]]
        assert outcome == b"main\n"
    else:
        assert launches == []
        assert "Git installation directory to PATH" in str(outcome)


def test_compare_skips_an_unreadable_windows_git_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cites red_proofs.toml#architecture-compare-skips-unreadable-windows-git-directories."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    compare = importlib.import_module("architecture_compare")
    unreadable = tmp_path / "unreadable"
    install = tmp_path / "installation"
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, (unreadable, install))))
    command = ["symbolic-ref", "--short", "HEAD"]
    launches: list[list[str]] = []

    def is_file(path: Path) -> bool:
        if path.parent == unreadable:
            raise PermissionError("Cannot read the configured directory")
        return path == install / "git.exe"

    def run_git(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        launches.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=b"main\n")

    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "platform", "win32")
        scoped.setattr(Path, "is_file", is_file)
        scoped.setattr(compare.subprocess, "run", run_git)
        outcome: bytes | PermissionError
        try:
            outcome = compare._git(tmp_path / "checkout", *command)
        except PermissionError as exc:
            outcome = exc

    assert outcome == b"main\n"
    assert launches == [[str(install.resolve() / "git.exe"), *command]]


def test_compare_reports_root_package_changes(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-reports-root-package-changes."""
    repo, *_ = comparison_repo
    with_package = _commit(repo, {"recall_interop/entry.py": "import recall.store\n"})
    _git(repo, "rm", "-r", "--", "recall_interop")
    _git(repo, "commit", "-qm", "Remove interop package")
    without_package = _git(repo, "rev-parse", "HEAD")
    edge = "`recall_interop.entry -> recall.store` (`recall_interop/entry.py:1`)"

    removed = _compare(repo, with_package, without_package)
    assert removed.returncode == 0, removed.stderr
    assert f"Removed {edge}" in removed.stdout

    added = _compare(repo, without_package, with_package, "--direct")
    assert added.returncode == 0, added.stderr
    assert f"Added {edge}" in added.stdout


def test_compare_refuses_unsupported_root_leaf(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-refuses-root-leaves."""
    repo, _, main, _ = comparison_repo
    _git(repo, "rm", "-r", "--", "recall_interop")
    blocked = _commit(repo, {"recall_interop": "Not a package.\n"})

    result = _compare(repo, main, blocked)
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert f"Unsupported package root in {blocked}: 'recall_interop'" in result.stderr


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("recall/Storage.py", "recall/storage.py"),
        ("recall/Examples/first.py", "recall/examples/second.py"),
        ("recall/caf\u00e9.py", "recall/cafe\u0301.py"),
    ],
    ids=["file-case", "directory-case", "unicode"],
)
def test_compare_rejects_snapshot_path_aliases(
    comparison_repo: tuple[Path, str, str, str], left: str, right: str,
) -> None:
    """Cites red_proofs.toml#architecture-compare-refuses-path-aliases."""
    repo, _, main, _ = comparison_repo
    blob = _git(repo, "rev-parse", "HEAD:recall/old.py")
    for name in (left, right):
        _git(repo, "-c", "core.ignoreCase=false", "-c", "core.precomposeUnicode=false",
             "update-index", "--add", "--cacheinfo", f"100644,{blob},{name}")
    _git(repo, "commit", "-qm", "Add equivalent source paths to the fixture tree")
    head = _git(repo, "rev-parse", "HEAD")

    result = _compare(repo, main, head)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert f"Conflicting snapshot paths in {head}" in result.stderr
    assert ascii(left) in result.stderr and ascii(right) in result.stderr


def test_compare_writes_utf8_to_redirected_stdout(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-writes-utf8-stdout."""
    repo, _, main, _ = comparison_repo
    module = "\u6e29\u5ea6"
    source = f"recall/{module}.py"
    head = _commit(repo, {source: "import recall.old\n"})

    result = subprocess.run(
        [sys.executable, "-X", "utf8", "tools/architecture_map.py", "--compare", main, head],
        cwd=repo, check=False, capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252:strict"},
    )

    assert result.returncode == 0, result.stderr
    edge = f"Added `recall.{module} -> recall.old` (`{source}:1`)"
    assert edge.encode("utf-8") in result.stdout


def test_compare_renders_metadata_as_literal_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#architecture-compare-renders-literal-metadata."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    compare = importlib.import_module("architecture_compare")
    edge = ("recall.entry", "recall.store")
    before = compare.Revision({}, {}, {}, {}, None, [])
    after = compare.Revision(
        {"recall.entry": "recall/entry.py"},
        {edge: {1}},
        {"recall.entry": 1.0},
        {edge: "Upward import: recall.entry (Research &\nDevelopment) imports recall.store (2 Storage)"},
        None,
        [{
            "id": "research",
            "modules": ["recall/entry.py"],
            "name": "Research &\nDevelopment",
            "verify": "docs/verify/research notes.md",
        }],
    )

    policy_lines = compare._policy_changes(before, after)
    feature_lines = compare._feature_changes(before, after, {"recall/entry.py"})

    assert (
        "- Head violation (import change): Upward import: recall.entry (Research &amp; Development)"
        " imports recall.store (2 Storage) (`recall/entry.py:1`)"
    ) in policy_lines
    assert "- Research &amp; Development, `recall.entry`. Verify with `docs/verify/research notes.md`." in feature_lines


def test_compare_reports_the_scope_of_cycle_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#architecture-compare-scopes-cycle-diagnostics."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    compare = importlib.import_module("architecture_compare")
    cycle = "Runtime import cycle: recall.entry -> recall.store -> recall.entry"
    before = compare.Revision({}, {}, {}, {}, cycle, [])
    after = compare.Revision({}, {}, {}, {}, cycle, [])

    assert compare._policy_changes(before, after) == [
        "## Layer and cycle diagnostics",
        "",
        "No changes in layers or in the detected cycle diagnostic.",
    ]


def test_compare_uses_committed_runtime_imports_and_policy(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-reports-added-imports and
    red_proofs.toml#architecture-compare-writes-no-bytecode.
    """
    repo, base, main, head = comparison_repo
    before_index = (repo / ".git" / "index").read_bytes()
    result = _compare(repo, "main", "feature")
    assert result.returncode == 0, result.stderr
    assert f"- Merge base `{base}` (requested base `{main}`)" in result.stdout
    assert f"- Head `{head}`" in result.stdout
    assert "Added `recall.service -> recall.store` (`recall/service.py:1`)" in result.stdout
    assert "Removed `recall.service -> recall.old` (`recall/service.py:1`)" in result.stdout
    assert "recall.service -> recall.high" not in result.stdout
    assert "Head violation (import change): Reviewed upward import restored: recall.service -> recall.store" in result.stdout
    assert "Head violation (policy change): Upward import: recall.service" in result.stdout
    assert "Test surface, `recall_mcp.entry -> recall.service`. Verify with `docs/verify/surface.md`." in result.stdout
    assert (repo / ".git" / "index").read_bytes() == before_index
    assert _git(repo, "rev-parse", "HEAD") == main
    assert (repo / "docs" / "ARCHITECTURE_MAP_GENERATED.md").read_text(encoding="utf-8") == "committed map\n"
    assert (repo / "recall" / "service.py").read_text(encoding="utf-8") == "dirty syntax !\n"
    assert not (repo / "tools" / "__pycache__").exists()
    direct = _compare(repo, "main", "feature", "--direct")
    assert direct.returncode == 0, direct.stderr
    assert f"- Base `{main}`" in direct.stdout
    assert "Removed `recall.service -> recall.high`" in direct.stdout


def test_compare_reuses_identical_architecture_inputs(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-reuses-identical-inputs."""
    repo, _, main, _ = comparison_repo
    notes = _commit(repo, {"notes.txt": "Repository description\n"})
    changed = _commit(repo, {"recall/service.py": "import recall.store\n"})
    assert notes != main

    probe = '''
import json
import sys
from pathlib import Path
from unittest.mock import Mock

repo = Path.cwd()
sys.path.insert(0, str(repo / "tools"))
import architecture_compare

main, notes, changed = sys.argv[1:]
scan = Mock(wraps=architecture_compare._scan)
architecture_compare._scan = scan
unchanged_report = architecture_compare.compare(repo, main, notes, direct=True)
unchanged_scans = scan.call_count
scan.reset_mock()
changed_report = architecture_compare.compare(repo, notes, changed, direct=True)
print(json.dumps([unchanged_scans, scan.call_count, unchanged_report, changed_report]))
'''
    result = subprocess.run(
        [sys.executable, "-E", "-B", "-c", probe, main, notes, changed],
        cwd=repo, check=False, capture_output=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    unchanged_scans, changed_scans, unchanged_report, changed_report = json.loads(result.stdout)

    assert changed_scans == 2
    assert "Added `recall.service -> recall.store` (`recall/service.py:1`)" in changed_report
    assert "No runtime import changes." in unchanged_report
    assert f"- Head `{notes}`" in unchanged_report
    assert unchanged_scans == 1


def test_compare_snapshot_blobs_share_git_batch_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#architecture-compare-keeps-git-blob-views."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    compare = importlib.import_module("architecture_compare")
    entries = [
        (b"a" * 40, "recall/__init__.py", b"VALUE = 1\n"),
        (b"b" * 40, "recall/store.py", b"class Storage: pass\n"),
    ]
    listing = b"".join(b"100644 blob %s\t%s\0" % (oid, path.encode()) for oid, path, _ in entries)
    batch_output = b"".join(b"%s blob %d\n%s\n" % (oid, len(blob), blob) for oid, _, blob in entries)
    batch_input = b"".join(oid + b"\n" for oid, _, _ in entries)

    def read_git(_repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
        if args[0] == "ls-tree":
            return listing
        assert args == ("cat-file", "--batch")
        assert stdin == batch_input
        return batch_output

    monkeypatch.setattr(compare, "_git", read_git)
    files = compare._snapshot_files(tmp_path, "fixture")

    assert files == {path: blob for _, path, blob in entries}
    for blob in files.values():
        view = memoryview(blob)
        assert view.readonly
        assert view.obj is batch_output


def test_compare_reverse_paths_type_check() -> None:
    """Cites red_proofs.toml#architecture-compare-types-reverse-paths."""
    if importlib.util.find_spec("mypy") is None:
        pytest.skip("mypy is in the dev extra")
    root = Path(__file__).resolve().parents[1]
    source = root / "tools" / "architecture_compare.py"
    reverse_paths = next(
        statement for statement in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(statement, ast.FunctionDef) and statement.name == "_reverse_paths"
    )
    assert reverse_paths.end_lineno is not None
    run = subprocess.run(
        [
            sys.executable, "-m", "mypy", "--no-incremental", f"--cache-dir={os.devnull}",
            "--follow-imports=silent", "--config-file", str(root / "pyproject.toml"), str(source),
        ],
        capture_output=True, text=True, cwd=root, check=False,
    )
    diagnostics = [line for line in run.stdout.splitlines() if ": error:" in line]
    assert run.returncode == 0 or (run.returncode == 1 and diagnostics), run.stderr or run.stdout
    problems = []
    for diagnostic in diagnostics:
        location, _, _ = diagnostic.partition(": error:")
        filename, _, line = location.rpartition(":")
        if Path(filename).name == source.name and reverse_paths.lineno <= int(line) <= reverse_paths.end_lineno:
            problems.append(diagnostic)
    assert problems == [], "\n".join(problems)


def test_compare_refuses_a_missing_runtime_lazy_target(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-refuses-missing-lazy-targets."""
    repo, *_ = comparison_repo
    before = _commit(repo, {"recall/service.py": "from recall import Storage\n"})
    _git(repo, "rm", "--", "recall/store.py")
    _git(repo, "commit", "-qm", "Remove the lazy implementation")
    head = _git(repo, "rev-parse", "HEAD")

    result = _compare(repo, before, head)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert f"Could not analyze {head}" in result.stderr
    assert "recall/service.py:1" in result.stderr
    assert "'recall.store' is absent from the scanned revision graph" in result.stderr


def test_compare_refuses_an_incomplete_source_graph(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-refuses-incomplete-source-graphs."""
    repo, _, main, _ = comparison_repo
    source = "recall/nested_code/entry.py"
    head = _commit(repo, {source: "import recall.old\n"})

    result = _compare(repo, main, head)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert f"Could not analyze {head}" in result.stderr
    assert f"Python sources missing from the scanned revision graph: {source!a}" in result.stderr


def test_compare_cleans_snapshots_after_analysis_failure(
    comparison_repo: tuple[Path, str, str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cites red_proofs.toml#architecture-compare-cleans-failed-snapshots."""
    repo, _, main, _ = comparison_repo
    invalid = _commit(repo, {"recall/service.py": "def broken(:\n    pass\n"})
    scratch = repo.parent / "snapshots"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))

    result = _compare(repo, main, invalid, "--direct")

    assert result.returncode == 2, result.stderr
    assert f"Could not analyze {invalid}:" in result.stderr
    assert "service.py" in result.stderr and "syntax" in result.stderr.lower()
    assert list(scratch.iterdir()) == []


def test_compare_reports_incomplete_historical_feature(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-validates-historical-features."""
    repo, _, main, _ = comparison_repo
    feature_path = "docs/feature_map.toml"
    feature = '[[feature]]\nid = "service"\nname = "Services"\nmodules = ["recall/service.py#service"]\n'
    incomplete = _commit(repo, {"recall/service.py": "import recall.store\n", feature_path: feature})
    complete = _commit(repo, {feature_path: feature + 'verify = "docs/verify/service.md"\n'})

    valid = _compare(repo, main, complete, "--direct")
    result = _compare(repo, main, incomplete, "--direct")

    assert valid.returncode == 0, valid.stderr
    assert "- Services, `recall.service`. Verify with `docs/verify/service.md`." in valid.stdout
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert f"Could not analyze {incomplete}:" in result.stderr
    assert feature_path in result.stderr and "verify" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("role", ["base", "head"])
def test_compare_names_unresolvable_revision(comparison_repo: tuple[Path, str, str, str], role: str) -> None:
    """Cites red_proofs.toml#architecture-compare-explains-revision-failures."""
    repo, *_ = comparison_repo
    revision = f"missing-{role}"
    base, head = (revision, "feature") if role == "base" else ("main", revision)

    result = _compare(repo, base, head)

    assert result.returncode == 2
    assert result.stdout == ""
    assert f"Cannot resolve {role} revision {revision!r}" in result.stderr


def test_compare_explains_unrelated_revisions(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-explains-revision-failures."""
    repo, *_ = comparison_repo
    unrelated = _git(repo, "commit-tree", "main^{tree}", "-m", "Unrelated architecture fixture")

    result = _compare(repo, "main", unrelated)

    assert result.returncode == 2
    assert result.stdout == ""
    assert f"No common ancestor for 'main' and {unrelated!r}" in result.stderr
    assert "--direct" in result.stderr


def test_compare_explains_shallow_history(comparison_repo: tuple[Path, str, str, str]) -> None:
    """Cites red_proofs.toml#architecture-compare-explains-revision-failures."""
    repo, *_ = comparison_repo
    shallow = repo.parent / "shallow"
    _git(repo, "clone", "--depth=1", "--no-single-branch", repo.as_uri(), str(shallow))
    shutil.copytree(repo / "tools", shallow / "tools")

    result = _compare(shallow, "main", "origin/feature")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "No common ancestor for 'main' and 'origin/feature' in the available shallow history" in result.stderr
    assert "Deepen the local history" in result.stderr
