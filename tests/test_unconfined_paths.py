"""The unconfined path ratchet (``scripts/check_unconfined_paths.py``): file access on a path joined or
walked under a root by hand is reported, and a file may hold no more of it than its recorded count.

The caught shapes are those of access-control findings CCA confirmed in RE-call: a settings file and
an ignore file written through a linked folder, a walk that entered a linked folder, and a file
published under a root by name.

Mutations that turn these tests red are ledger rows ``red_proofs.toml#unconfined-paths-*``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_unconfined_paths", Path(__file__).parents[1] / "scripts" / "check_unconfined_paths.py"
)
assert _SPEC is not None and _SPEC.loader is not None
check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check)


def _calls(body: str) -> list[str]:
    source = "def f(root, project_root, name, data):\n" + "".join(f"    {line}\n" for line in body.splitlines())
    return [call for _, _, call in check.findings("m.py", source)]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "target = project_root / '.codex' / 'config.toml'\natomic_write_bytes(target, data)",
            ["atomic_write_bytes(target, data)"], id="settings-file",
        ),
        pytest.param(
            "with (project_root.resolve() / '.gitignore').open('a') as handle:\n    handle.write(data)",
            ["(project_root.resolve() / '.gitignore').open('a')"], id="ignore-file",
        ),
        pytest.param(
            "for entry in os.scandir(root):\n    path = Path(entry.path)\n    path.read_text()",
            ["path.read_text()"], id="walk",
        ),
        pytest.param("[p.read_text() for p in sorted(root.rglob('*.md'))]", ["p.read_text()"], id="comprehension"),
        pytest.param("path = root.joinpath(name)\nopen(path, 'rb')", ["open(path, 'rb')"], id="joinpath"),
        pytest.param(
            "if within(root, root / name) is None:\n    return\n(root / name).read_bytes()",
            ["(root / name).read_bytes()"], id="checked-then-read-the-original",
        ),
        pytest.param(
            "paths = [p for p in root.rglob('*.md') if p.name != name]\nfor path in paths:\n    path.read_text()",
            ["path.read_text()"], id="filtered-comprehension",
        ),
        pytest.param(
            "for number, path in enumerate(root.rglob('*.md')):\n    path.read_text()",
            ["path.read_text()"], id="enumerate",
        ),
        pytest.param("for path in tuple(root.rglob('*.md')):\n    path.read_text()", ["path.read_text()"], id="tuple"),
        pytest.param("for path in set(root.rglob('*.md')):\n    path.read_text()", ["path.read_text()"], id="set"),
        pytest.param("path = next(root.rglob('*.md'))\npath.read_text()", ["path.read_text()"], id="next"),
        pytest.param(
            "first = root / name if data else Path(name)\nsecond = Path(name) if data else root / name\n"
            "first.read_text()\nsecond.read_text()",
            ["first.read_text()", "second.read_text()"], id="conditional",
        ),
    ],
)
def test_a_path_placed_under_a_root_by_hand_is_reported(body: str, expected: list[str]) -> None:
    """red_proofs.toml#unconfined-paths-walk-not-tracked, red_proofs.toml#unconfined-paths-wrappers-not-followed,
    red_proofs.toml#unconfined-paths-comprehension-not-followed, red_proofs.toml#unconfined-paths-conditional-not-followed"""
    assert _calls(body) == expected


@pytest.mark.parametrize(
    "call",
    [
        pytest.param("os.replace(tmp, root / name)", id="os-replace"),
        pytest.param("shutil.copy(name, root / name)", id="shutil-copy"),
        pytest.param("tmp.replace(root / name)", id="path-replace"),
        pytest.param("tmp.rename(root / name)", id="path-rename"),
        pytest.param("tmp.replace(target=root / name)", id="path-replace-keyword"),
        pytest.param("open(file=root / name)", id="open-keyword"),
        pytest.param("atomic_write_bytes(path=root / name, data=data)", id="atomic-write-keyword"),
    ],
)
def test_a_path_by_hand_is_reported_wherever_the_call_takes_it(call: str) -> None:
    """red_proofs.toml#unconfined-paths-later-argument-ignored, red_proofs.toml#unconfined-paths-keyword-ignored,
    red_proofs.toml#unconfined-paths-method-argument-ignored"""
    assert _calls(call) == [call]


@pytest.mark.parametrize(
    "named",
    [
        "os.listdir", "os.lstat", "os.chmod", "os.access", "os.mkdir", "os.makedirs", "os.rename", "os.rmdir",
        "os.link", "os.symlink", "os.path.exists", "os.path.lexists", "os.path.isfile", "os.path.isdir", "shutil.copy2",
        ".rmdir", ".symlink_to", ".hardlink_to",
    ],
)
def test_each_ordinary_file_call_is_an_access(named: str) -> None:
    """red_proofs.toml#unconfined-paths-function-missing, red_proofs.toml#unconfined-paths-method-missing"""
    call = f"(root / name){named}(data)" if named.startswith(".") else f"{named}(root / name, data)"
    assert _calls(call) == [call]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("path = confined(root, name)\npath.read_bytes()", id="confined"),
        pytest.param("for p in root.rglob('*.md'):\n    p = within(root, p)\n    p.read_text()", id="walk-within"),
        pytest.param(
            "paths = [within(root, p) for p in root.rglob('*.md')]\nfor path in paths:\n    path.read_text()",
            id="comprehension-within",
        ),
        pytest.param("path = root / name\npath = resolved_within(root, path)\npath.open()", id="rebound"),
        pytest.param("return root / name", id="no-access"),
        pytest.param("name.replace('a', 'b')", id="string-method"),
        pytest.param("text.replace(str(root / name), '')", id="string-replace-of-a-path"),
        pytest.param("dataclasses.replace(item, path=root / name)", id="dataclass-replace"),
        pytest.param("# UNCONFINED: the folder is made by this process\n(root / name).read_bytes()", id="reasoned"),
    ],
)
def test_a_confined_or_reasoned_access_is_not_reported(body: str) -> None:
    """red_proofs.toml#unconfined-paths-rebinding-ignored,
    red_proofs.toml#unconfined-paths-comprehension-element-ignored,
    red_proofs.toml#unconfined-paths-any-replace-argument"""
    assert _calls(body) == []


@pytest.mark.parametrize("comment", ["# UNCONFINED:", "# UNCONFINED: ok", "# fine"], ids=["empty", "short", "other"])
def test_a_marker_without_a_reason_does_not_count(comment: str) -> None:
    """red_proofs.toml#unconfined-paths-bare-marker"""
    assert _calls(f"{comment}\n(root / name).read_bytes()") == ["(root / name).read_bytes()"]


def test_a_nested_function_is_reported_once() -> None:
    assert _calls("def g():\n    return (root / name).read_text()\nreturn g") == ["(root / name).read_text()"]


def test_a_call_with_two_paths_by_hand_is_reported_once() -> None:
    """red_proofs.toml#unconfined-paths-reported-per-path"""
    assert _calls("os.replace(root / data, root / name)") == ["os.replace(root / data, root / name)"]


def test_the_command_fails_on_a_new_site_and_passes_once_it_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One recorded site passes; a second in the same file fails and names both.
    red_proofs.toml#unconfined-paths-rise-allowed"""
    module = tmp_path / "recall" / "mod.py"
    module.parent.mkdir()
    first = "def f(root):\n    return (root / 'a').read_text()\n"
    module.write_text(first, encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "BASELINE", tmp_path / "baseline.json")

    monkeypatch.setattr("sys.argv", ["check_unconfined_paths.py", "--write-baseline"])
    assert check.main() == 0
    assert json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8")) == {"recall/mod.py": 1}
    monkeypatch.setattr("sys.argv", ["check_unconfined_paths.py"])
    assert check.main() == 0
    capsys.readouterr()

    module.write_text(first + "def g(root):\n    return (root / 'b').read_text()\n", encoding="utf-8")
    assert check.main() == 1
    out = capsys.readouterr().out
    assert "recall/mod.py:2: unconfined path" in out and "recall/mod.py:4: unconfined path" in out

    module.write_text("", encoding="utf-8")
    assert check.main() == 0
    assert "could fall by 1" in capsys.readouterr().out


def test_a_tree_without_the_packages_is_not_a_clean_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["check_unconfined_paths.py"])
    assert check.main() == 2
