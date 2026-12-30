"""Tests for `tools/architecture_map.py`.

The committed map is a CI contract (`--check` in the architecture job), so what it depends on
decides which PRs have to regenerate it. It must change when the import graph changes and must not
change otherwise: a map that hashed source bytes went stale on every code PR and made any two open
code PRs conflict on its fingerprint line.

grimp is in the `analysis` extra only, so these run in CI's architecture job, which installs it.
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("grimp")

_SPEC = importlib.util.spec_from_file_location(
    "architecture_map", Path(__file__).resolve().parents[1] / "tools" / "architecture_map.py"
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
        shutil.copyfile(Path(architecture_map.__file__).with_name(name), tools / name)
    return repo, base, main, head


def _compare(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-E", "tools/architecture_map.py", "--compare", *args],
        cwd=repo, check=False, capture_output=True, encoding="utf-8",
    )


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
    refused = _compare(repo, "main", "missing-ref")
    assert refused.returncode == 2
    assert refused.stdout == ""
    assert "fatal" in refused.stderr
