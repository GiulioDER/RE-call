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
import re
import shutil
import subprocess
import sys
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
        pytest.param("q = root / name\nseen[q] = 1\nq.read_text()", ["q.read_text()"], id="used-as-an-index"),
        pytest.param("(a, *b) = root.glob('*.md')\nopen(a)\nopen(b)", ["open(a)", "open(b)"], id="unpacked"),
        pytest.param(
            "p = root / name\nx = [p for p in data]\np.read_text()", ["p.read_text()"], id="comprehension-reuses-the-name",
        ),
        pytest.param(
            "[(q := root / n) for n in data]\nq.read_text()", ["q.read_text()"], id="assigned-inside-a-comprehension",
        ),
        pytest.param("p: Path = root / name\np.read_text()", ["p.read_text()"], id="annotated-assignment"),
        pytest.param(
            "with os.scandir(root) as entries:\n    for entry in entries:\n        open(entry.path)",
            ["open(entry.path)"], id="with-as",
        ),
        pytest.param(
            "Path(str(root / name).replace('.md', '.json')).write_text('x')",
            ["Path(str(root / name).replace('.md', '.json')).write_text('x')"], id="edited-as-text",
        ),
        pytest.param(
            "s = str(root / name).replace('a', 'b')\nopen(s)", ["open(s)"], id="edited-as-text-then-opened",
        ),
        pytest.param(
            "q = (root / name).replace(confined(root, name))\nq.read_text()",
            ["(root / name).replace(confined(root, name))"], id="moved-to-a-confined-path",
        ),
    ],
)
def test_a_path_placed_under_a_root_by_hand_is_reported(body: str, expected: list[str]) -> None:
    """red_proofs.toml#unconfined-paths-annotated-not-followed,
    red_proofs.toml#unconfined-paths-comprehension-binds-outside,
    red_proofs.toml#unconfined-paths-comprehension-not-followed,
    red_proofs.toml#unconfined-paths-comprehension-question-binds-outside,
    red_proofs.toml#unconfined-paths-comprehension-walrus-lost,
    red_proofs.toml#unconfined-paths-conditional-not-followed,
    red_proofs.toml#unconfined-paths-target-read-as-bound,
    red_proofs.toml#unconfined-paths-text-edit-count-ignored,
    red_proofs.toml#unconfined-paths-text-edit-not-followed, red_proofs.toml#unconfined-paths-walk-not-tracked,
    red_proofs.toml#unconfined-paths-with-as-not-followed, red_proofs.toml#unconfined-paths-wrappers-not-followed"""
    assert _calls(body) == expected


@pytest.mark.parametrize(
    "call",
    [
        pytest.param("os.replace(tmp, root / name)", id="os-replace"),
        pytest.param("shutil.copy(name, root / name)", id="shutil-copy"),
        pytest.param("tmp.replace(root / name)", id="path-replace"),
        pytest.param("(root / name).replace(tmp)", id="path-replace-receiver"),
        pytest.param("tmp.rename(root / name)", id="path-rename"),
        pytest.param("tmp.replace(target=root / name)", id="path-replace-keyword"),
        pytest.param("open(file=root / name)", id="open-keyword"),
        pytest.param("atomic_write_bytes(path=root / name, data=data)", id="atomic-write-keyword"),
    ],
)
def test_a_path_by_hand_is_reported_wherever_the_call_takes_it(call: str) -> None:
    """red_proofs.toml#unconfined-paths-later-argument-ignored, red_proofs.toml#unconfined-paths-keyword-ignored,
    red_proofs.toml#unconfined-paths-method-argument-ignored, red_proofs.toml#unconfined-paths-moved-path-ignored"""
    assert _calls(call) == [call]


@pytest.mark.parametrize(
    "named",
    [
        "os.listdir", "os.lstat", "os.chmod", "os.access", "os.mkdir", "os.makedirs", "os.rename", "os.rmdir",
        "os.link", "os.symlink", "os.path.exists", "os.path.lexists", "os.path.isfile", "os.path.isdir", "shutil.copy2",
        ".rmdir", ".symlink_to", ".hardlink_to",
        "io.open", "os.open", "os.stat", "os.scandir", "os.walk", "os.unlink", "os.remove",
        "shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.rmtree", "sqlite3.connect",
        ".write_text", ".stat", ".lstat", ".exists", ".is_file", ".is_dir",
        ".mkdir", ".touch", ".unlink", ".chmod", ".iterdir", "atomic_create_bytes",
    ],
)
def test_each_ordinary_file_call_is_an_access(named: str) -> None:
    """red_proofs.toml#unconfined-paths-function-missing, red_proofs.toml#unconfined-paths-method-missing,
    red_proofs.toml#unconfined-paths-first-functions-missing, red_proofs.toml#unconfined-paths-first-methods-missing,
    red_proofs.toml#unconfined-paths-walk-not-an-access, red_proofs.toml#unconfined-paths-atomic-create-missing"""
    call = f"(root / name){named}(data)" if named.startswith(".") else f"{named}(root / name, data)"
    assert _calls(call) == [call]


@pytest.mark.parametrize(
    "path",
    [
        "str(root / name)", "os.fspath(root / name)", "list(root.rglob('*'))", "root.iterdir()", "root.walk()",
        "(root / name).expanduser()", "(root / name).absolute()", "(root / name).with_name(data)",
        "(root / name).with_suffix(data)", "(root / name).parent",
    ],
)
def test_a_path_by_hand_stays_one_in_another_form(path: str) -> None:
    """red_proofs.toml#unconfined-paths-text-form-not-followed, red_proofs.toml#unconfined-paths-same-path-not-followed,
    red_proofs.toml#unconfined-paths-walk-form-missing, red_proofs.toml#unconfined-paths-parent-not-followed"""
    assert _calls(f"open({path})") == [f"open({path})"]


@pytest.mark.parametrize(
    "word", ["folder", "corpus", "project", "workspace", "repo", "home", "dir", "directory", "base", "ROOT"]
)
def test_each_word_for_a_root_names_one(word: str) -> None:
    """red_proofs.toml#unconfined-paths-root-word-missing"""
    assert _calls(f"open({word} / name)") == [f"open({word} / name)"]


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
        pytest.param("self.p = root / name\nself.open()", id="attribute-target"),
        pytest.param("out[i] = root / name\nopen(i)", id="subscript-target"),
        pytest.param("x = [p for p in root.iterdir()]\np.read_text()", id="comprehension-variable-ends-with-it"),
        pytest.param("return root / name", id="no-access"),
        pytest.param("name.replace('a', 'b')", id="string-method"),
        pytest.param("text.replace(str(root / name), '')", id="string-replace-of-a-path"),
        pytest.param("s = str(root / name)\ns.replace('a', 'b')", id="string-replace-on-the-text-of-a-path"),
        pytest.param("str(root / name).replace('a', 'b')", id="string-replace-on-a-path-as-text"),
        pytest.param("dataclasses.replace(item, path=root / name)", id="dataclass-replace"),
        pytest.param("# UNCONFINED: the folder is made by this process\n(root / name).read_bytes()", id="reasoned"),
        pytest.param(
            "# UNCONFINED: the folder is made by this process\n"
            "(root / name).write_bytes(confined(root, data).read_bytes())",
            id="reasoned-beside-a-confined-access",
        ),
        pytest.param(
            "# UNCONFINED: created 2 lines above by this process\n(root / name).read_bytes()",
            id="reasoned-with-a-number",
        ),
        pytest.param("# UNCONFINED: créé à côté\n(root / name).read_bytes()", id="reasoned-with-accents"),
    ],
)
def test_a_confined_or_reasoned_access_is_not_reported(body: str) -> None:
    """red_proofs.toml#unconfined-paths-any-replace-argument,
    red_proofs.toml#unconfined-paths-comprehension-binds-outside,
    red_proofs.toml#unconfined-paths-comprehension-element-ignored,
    red_proofs.toml#unconfined-paths-comprehension-question-binds-outside,
    red_proofs.toml#unconfined-paths-marker-ascii-only, red_proofs.toml#unconfined-paths-marker-words-in-a-row,
    red_proofs.toml#unconfined-paths-rebinding-ignored, red_proofs.toml#unconfined-paths-target-read-as-bound,
    red_proofs.toml#unconfined-paths-text-replace-counted"""
    assert _calls(body) == []


@pytest.mark.parametrize(
    "comment",
    [
        pytest.param("# UNCONFINED:", id="empty"),
        pytest.param("# UNCONFINED: ok", id="short"),
        pytest.param("# UNCONFINED: todo", id="one-word"),
        pytest.param("# UNCONFINED: <reason>", id="placeholder"),
        pytest.param("# UNCONFINED: made here", id="two-words"),
        pytest.param("# fine", id="other"),
    ],
)
def test_a_marker_without_a_reason_does_not_count(comment: str) -> None:
    """red_proofs.toml#unconfined-paths-bare-marker, red_proofs.toml#unconfined-paths-one-word-reason"""
    assert _calls(f"{comment}\n(root / name).read_bytes()") == ["(root / name).read_bytes()"]


def test_a_marker_above_two_accesses_excuses_neither() -> None:
    """red_proofs.toml#unconfined-paths-marker-covers-a-whole-line"""
    line = "(root / name).write_bytes((root / data).read_bytes())"
    assert _calls(f"# UNCONFINED: the source is made by this process\n{line}") == ["(root / data).read_bytes()", line]


def test_a_marker_that_is_not_a_comment_does_not_count() -> None:
    """red_proofs.toml#unconfined-paths-marker-in-a-string"""
    text = "note = '# UNCONFINED: the folder is made by this process'"
    assert _calls(f"{text}\n(root / name).read_bytes()") == ["(root / name).read_bytes()"]


@pytest.mark.parametrize("define", ["def", "async def"])
def test_a_nested_function_is_reported_once(define: str) -> None:
    """red_proofs.toml#unconfined-paths-nested-async-reported-twice"""
    assert _calls(f"{define} g():\n    return (root / name).read_text()\nreturn g") == ["(root / name).read_text()"]


def test_a_call_with_two_paths_by_hand_is_reported_once() -> None:
    """red_proofs.toml#unconfined-paths-reported-per-path"""
    assert _calls("os.replace(root / data, root / name)") == ["os.replace(root / data, root / name)"]


def test_the_packages_are_those_the_containment_rule_covers() -> None:
    """red_proofs.toml#unconfined-paths-package-dropped"""
    rule = Path(__file__).parents[1] / "tools" / "ast-grep" / "rules" / "containment-via-confined.yml"
    files = re.search(r"^files:\n((?:  - .+\n)+)", rule.read_text(encoding="utf-8"), re.MULTILINE)
    assert files is not None, f"no `files` list in {rule.name}"
    covered = set(re.findall(r"^  - (.+)$", files[1], re.MULTILINE))
    scanned = {f"{package}/**/*.py" for package in check.PACKAGES}
    assert scanned == covered, (
        f"only in {rule.name}: {sorted(covered - scanned)}; only in PACKAGES: {sorted(scanned - covered)}"
    )


def _build_packages(tree: Path) -> None:
    for package in check.PACKAGES:
        (tree / package).mkdir()
        (tree / package / "__init__.py").touch()


def test_the_command_fails_on_a_new_site_and_passes_once_it_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One recorded site passes; a second in the same file fails, names both and says where a reason goes and
    what a moved file needs.
    red_proofs.toml#unconfined-paths-marker-line-unsaid
    red_proofs.toml#unconfined-paths-moved-file-remedy-unsaid
    red_proofs.toml#unconfined-paths-rise-allowed"""
    module = tmp_path / "recall" / "mod.py"
    _build_packages(tmp_path)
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
    out, err = capsys.readouterr()
    assert "recall/mod.py:2: unconfined path" in out and "recall/mod.py:4: unconfined path" in out
    assert "directly above the line where the call starts" in err
    assert "moved, renamed or split file, rerun with --write-baseline" in err

    module.write_text("", encoding="utf-8")
    assert check.main() == 0
    assert "could fall by 1" in capsys.readouterr().out


def _run_over(tree: Path, module: bytes, *arguments: str) -> subprocess.CompletedProcess[str]:
    """The command, run as CI runs it, over the packages in `tree` with `module` in one and an empty baseline."""
    (tree / "scripts").mkdir()
    (tree / "recall" / "mod.py").write_bytes(module)
    (tree / "scripts" / "unconfined_paths_baseline.json").write_text("{}", encoding="utf-8")
    script = shutil.copy(check.__file__, tree / "scripts")
    return subprocess.run([sys.executable, script, *arguments], capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize(
    ("module", "reason"),
    [
        pytest.param(b"def f(:\n", "line 1", id="syntax-error"),
        pytest.param(b"name = '\xe9'\n", "can't decode byte 0xe9", id="not-utf-8"),
    ],
)
def test_a_file_that_cannot_be_parsed_is_named_and_refuses_a_verdict(tmp_path: Path, module: bytes, reason: str) -> None:
    """red_proofs.toml#unconfined-paths-unread-file-passed-over"""
    _build_packages(tmp_path)
    result = _run_over(tmp_path, module)
    assert result.returncode == 2, result.stderr
    assert "recall/mod.py: could not be read or parsed: " in result.stderr and reason in result.stderr


def test_a_file_that_cannot_be_read_is_named_and_refuses_a_verdict(tmp_path: Path) -> None:
    """red_proofs.toml#unconfined-paths-unread-error-uncaught"""
    _build_packages(tmp_path)
    (tmp_path / "recall" / "folder.py").mkdir()
    result = _run_over(tmp_path, b"")
    assert result.returncode == 2, result.stderr
    assert "recall/folder.py: could not be read or parsed: " in result.stderr


def test_a_file_with_a_byte_order_mark_is_checked_as_any_other(tmp_path: Path) -> None:
    """red_proofs.toml#unconfined-paths-byte-order-mark-refused"""
    _build_packages(tmp_path)
    result = _run_over(tmp_path, b"\xef\xbb\xbfdef f(root):\n    return (root / 'a').read_text()\n")
    assert "recall/mod.py:2: unconfined path" in result.stdout, result.stderr
    assert result.returncode == 1


@pytest.mark.parametrize("arguments", [pytest.param([], id="check"), pytest.param(["--write-baseline"], id="write")])
@pytest.mark.parametrize("folder_left", [False, True], ids=["absent", "no-python-file"])
def test_a_missing_package_is_named_and_refuses_a_verdict(
    tmp_path: Path, arguments: list[str], folder_left: bool
) -> None:
    """red_proofs.toml#unconfined-paths-missing-package-passed-over"""
    _build_packages(tmp_path)
    missing = tmp_path / check.PACKAGES[-1]
    (missing / "__init__.py").unlink()
    if not folder_left:
        missing.rmdir()
    result = _run_over(tmp_path, b"", *arguments)
    assert result.returncode == 2, result.stdout
    assert f"no Python file in {missing.name} under" in result.stderr
    assert (tmp_path / "scripts" / "unconfined_paths_baseline.json").read_text(encoding="utf-8") == "{}"


def test_a_tree_without_the_packages_is_not_a_clean_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["check_unconfined_paths.py"])
    assert check.main() == 2
