"""``scripts/new`` and ``scripts/check``: the two commands an agent is told to run.

Invariant: ``scripts/new <kind> <id>`` writes a stub map entry and verify file that the map check
refuses, field by field and with a fix on each line, until every placeholder is filled; and
``scripts/check`` rewrites the generated page from its source, reports each check's failure with a
``; fix: `` line, and passes only when every check does. Failure mode caught: a stub committed
unfilled, a page an agent is left to regenerate by hand, and a failure that says what is wrong but
not what to do, which sends the next agent into the checker's source.

Each test runs against a small fixture repository (``tests.test_feature_map._repo``), never the
live tree, so a correct edit to the real map cannot fail it. Each behaviour test cites the row of
``tests/red_proofs.toml`` whose mutation it was seen failing under.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tomllib
from contextlib import AbstractContextManager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from recall import state_dir
from tests.test_feature_map import FEATURE, REPO, VERIFY, _problems, _repo, fmap


def _module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


new = _module("contract_new")
check = _module("contract_check")


INDEX = "docs/verify/README.md"


def _tooled(tmp_path: Path, toml: str = FEATURE) -> Path:
    """The fixture repository, under ``tmp_path/repo``, with the map tool, the check it loads and
    an index of verify files where the walker reads them."""
    toml = toml.replace('"scripts/*"', f'"scripts/*", "tools/*", "{INDEX}"')
    root = _repo(tmp_path / "repo", toml)
    with (root / ".git/info/exclude").open("a", encoding="utf-8") as exclude:
        exclude.write("\n.recall/\n")
    (root / "tools").mkdir(exist_ok=True)
    shutil.copy(REPO / "tools" / "feature_map.py", root / "tools" / "feature_map.py")
    shutil.copy(REPO / "scripts" / "check_docs.py", root / "scripts" / "check_docs.py")
    shutil.copy(REPO / "scripts" / "changelog_fragments.py", root / "scripts" / "changelog_fragments.py")
    index = root / fmap.verify_dir(root) / "README.md"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text("# Verify\n\n## Features\n\n- [search](search.md): Search.\n", encoding="utf-8")
    return root


def _files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*")
            if path.is_file() and not {".git", ".recall"} & set(path.relative_to(root).parts)}


def _checker(tmp_path: Path, name: str, code: int, text: str) -> list[str]:
    """A stand-in check outside the fixture repository, so the map check does not see it."""
    script = tmp_path / f"{name}.py"
    script.write_text(f"print({text!r})\nraise SystemExit({code})\n", encoding="utf-8")
    return [str(script)]


def test_new_writes_stubs_the_map_check_refuses_until_filled(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """red_proofs.toml#contract-new-stub-is-refused"""
    root = _tooled(tmp_path)
    assert new.main(["command", "ping"], root) == 0
    out = capsys.readouterr().out
    assert "Starting example of kind command: search" in out and "  - CHANGELOG.md" in out
    verify = "docs/verify/ping.md"
    ids = [f["id"] for f in tomllib.loads((root / fmap.SOURCE).read_text(encoding="utf-8"))["feature"]]
    assert ids == ["search", "ping"]
    found = _problems(root)
    flagged = {line.split(":")[0].split(".", 1)[1] for line in found if line.startswith("ping.")}
    assert flagged == {"area", "name", "summary", "scripts", "cli", "mcp", "modules", "tests", "docs", "change"}
    assert f"ping: {verify} still holds the placeholder {fmap.PLACEHOLDER} on line 1, 3, 7, 14, 23" in found
    assert f"{INDEX} still holds the placeholder {fmap.PLACEHOLDER} on line 6" in found
    assert "- [ping](ping.md): " in (root / INDEX).read_text(encoding="utf-8")
    assert all(line.startswith(("ping", INDEX)) for line in found), found


def test_new_writes_nothing_an_agent_cannot_edit(tmp_path: Path) -> None:
    """Claude Code asks before every agent edit under ``.claude/``, so a stub written there is one
    the agent cannot fill, and ``scripts/check`` stays red.
    red_proofs.toml#contract-new-scaffolds-outside-claude"""
    root = _tooled(tmp_path)
    before = _files(root)
    assert new.main(["command", "ping"], root) == 0
    after = _files(root)
    changed = sorted(path for path in after if before.get(path) != after[path])
    assert changed and [path for path in changed if path.startswith(".claude/")] == [], changed


def test_map_check_accepts_a_completed_scaffold(tmp_path: Path) -> None:
    """red_proofs.toml#contract-new-completed-scaffold"""
    root = _tooled(tmp_path)
    assert new.main(["command", "ping"], root) == 0
    index = root / INDEX
    verify = index.with_name("ping.md")
    verify.write_text('# Ping\n\n```verify\npython -c "import recall.ping"\n```\n', encoding="utf-8")
    index.write_text(index.read_text(encoding="utf-8").replace("FILL IN: its name.", "Ping."), encoding="utf-8")
    (root / "recall/ping.py").touch()
    (root / "tests/test_ping.py").touch()
    (root / "docs/PING.md").write_text("# Ping\n", encoding="utf-8")
    cli = root / "recall/cli.py"
    cli.write_text(cli.read_text(encoding="utf-8").replace('{"index"}', '{"index", "ping"}'), encoding="utf-8")

    source = root / fmap.SOURCE
    existing, heading, _ = source.read_text(encoding="utf-8").rpartition('[[feature]]\nid = "ping"\n')
    assert heading
    source.write_text(existing + heading + f'''area = "Read path"
name = "Ping"
summary = "Explain why the FILL IN: label marks a scaffold."
kind = "command"
verify = "{verify.relative_to(root).as_posix()}"
cli = ["ping"]
modules = ["recall/ping.py"]
tests = ["tests/test_ping.py"]
docs = ["docs/PING.md"]
change = ["docs/PING.md"]
''', encoding="utf-8")

    assert _problems(root) == []


def test_new_refuses_an_unknown_kind_and_a_taken_id(tmp_path: Path) -> None:
    root = _tooled(tmp_path)
    before = (root / fmap.SOURCE).read_text(encoding="utf-8")
    assert new.main(["widget", "ping"], root) == 2
    assert new.main(["command", "search"], root) == 2
    assert new.main(["command", "Bad_Id"], root) == 2
    assert (root / fmap.SOURCE).read_text(encoding="utf-8") == before


def test_new_leaves_the_checkout_intact_when_the_index_is_missing(tmp_path: Path) -> None:
    """red_proofs.toml#contract-new-requires-index"""
    root = _tooled(tmp_path)
    (root / INDEX).unlink()
    before = (root / fmap.SOURCE).read_bytes()

    assert new.main(["command", "ping"], root) == 2
    assert (root / fmap.SOURCE).read_bytes() == before
    assert not (root / INDEX).with_name("ping.md").exists()


def test_new_refuses_a_second_writer_before_editing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-new-locks-checkout"""
    root = _tooled(tmp_path)
    lock = root / ".recall" / "contract-new"
    lock.parent.mkdir()
    before = (root / fmap.SOURCE).read_bytes()

    with new.config_lock.configuration_lock(lock):
        clock = iter((0.0, 31.0))
        monkeypatch.setattr(new.config_lock, "time", SimpleNamespace(monotonic=clock.__next__))
        assert new.main(["command", "ping"], root) == 2
    assert (root / fmap.SOURCE).read_bytes() == before
    assert not (root / INDEX).with_name("ping.md").exists()


def test_new_recovers_after_an_abandoned_lock(tmp_path: Path) -> None:
    """red_proofs.toml#contract-new-abandoned-lock"""
    root = _tooled(tmp_path)
    (root / ".git" / "recall-contract-new.lock").mkdir()

    assert new.main(["command", "ping"], root) == 0
    assert "[ping](ping.md)" in (root / INDEX).read_text(encoding="utf-8")


def test_new_scaffolds_with_read_only_git_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-new-read-only-git"""
    root = _tooled(tmp_path)
    lock = new.config_lock.configuration_lock

    def deny_git_writes(path: Path) -> AbstractContextManager[None]:
        if path.is_relative_to(root / ".git"):
            raise PermissionError("test Git metadata is read-only")
        return lock(path)

    monkeypatch.setattr(new.config_lock, "configuration_lock", deny_git_writes)
    assert new.main(["command", "ping"], root) == 0
    assert "[ping](ping.md)" in (root / INDEX).read_text(encoding="utf-8")


def test_new_creates_owner_only_state_dir_on_posix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-new-private-state-dir"""
    root = _tooled(tmp_path)
    directory = root / ".recall"
    modes: list[int] = []
    mkdir = Path.mkdir

    def observe_mkdir(path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        if path == directory:
            modes.append(mode)
            mode = 0o777
        mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(state_dir, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(Path, "mkdir", observe_mkdir)
    assert new.main(["command", "ping"], root) == 0
    assert modes == [0o700]
    assert (directory / ".gitignore").is_file()


def test_new_refuses_a_verify_filename_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#contract-new-portable-name"""
    root = _tooled(tmp_path)
    before = (root / fmap.SOURCE).read_bytes()
    (root / INDEX).with_name("PiNg.md").write_text("# A preexisting verify page", encoding="utf-8")
    destination = (root / INDEX).with_name("ping.md")
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: path != destination and exists(path))

    assert new.main(["command", "ping"], root) == 2
    assert "choose another id" in capsys.readouterr().out
    assert (root / fmap.SOURCE).read_bytes() == before


def test_new_restores_the_index_when_the_map_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#contract-new-restores-index"""
    root = _tooled(tmp_path)
    map_path, index = root / fmap.SOURCE, root / INDEX
    previous_map, previous_index = map_path.read_bytes(), index.read_bytes()
    write = new.atomic_write_bytes

    def fail_map_write(path: Path, data: bytes) -> None:
        if path == map_path:
            raise PermissionError("test map write failed")
        write(path, data)

    monkeypatch.setattr(new, "atomic_write_bytes", fail_map_write)
    assert new.main(["command", "ping"], root) == 2
    assert index.read_bytes() == previous_index
    assert map_path.read_bytes() == previous_map
    assert not index.with_name("ping.md").exists()
    assert not (root / ".git" / "recall-contract-new.lock").exists()


@pytest.mark.parametrize("published", [False, True])
def test_new_handles_interruption_at_map_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: bool,
) -> None:
    """red_proofs.toml#contract-new-interrupted-publication"""
    root = _tooled(tmp_path)
    map_path, index = root / fmap.SOURCE, root / INDEX
    write = new.atomic_write_bytes

    def interrupt_map_write(path: Path, data: bytes) -> None:
        if path != map_path or published:
            write(path, data)
        if path == map_path:
            raise KeyboardInterrupt

    monkeypatch.setattr(new, "atomic_write_bytes", interrupt_map_write)
    with pytest.raises(KeyboardInterrupt):
        new.main(["command", "ping"], root)

    data = tomllib.loads(map_path.read_text(encoding="utf-8"))
    assert any(feature["id"] == "ping" for feature in data["feature"]) is published
    assert ("[ping](ping.md)" in index.read_text(encoding="utf-8")) is published
    assert index.with_name("ping.md").is_file() is published


def test_new_restores_index_when_verify_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#contract-new-independent-cleanup"""
    root = _tooled(tmp_path)
    map_path, index = root / fmap.SOURCE, root / INDEX
    previous_index = index.read_bytes()
    verify = index.with_name("ping.md")
    write, unlink = new.atomic_write_bytes, Path.unlink

    def fail_map_write(path: Path, data: bytes) -> None:
        if path == map_path:
            raise PermissionError("test map write failed")
        write(path, data)

    def fail_verify_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == verify:
            raise PermissionError("test verify unlink failed")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(new, "atomic_write_bytes", fail_map_write)
    monkeypatch.setattr(Path, "unlink", fail_verify_unlink)
    assert new.main(["command", "ping"], root) == 2
    assert index.read_bytes() == previous_index
    diagnostic = capsys.readouterr().err
    assert "test map write failed" in diagnostic and "test verify unlink failed" in diagnostic


def test_new_rolls_back_after_map_write_failure_even_if_map_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#contract-new-rollback-without-map-read"""
    root = _tooled(tmp_path)
    map_path, index = root / fmap.SOURCE, root / INDEX
    previous_index = index.read_bytes()
    write, read = new.atomic_write_bytes, Path.read_bytes
    map_blocked = False

    def fail_map_write(path: Path, data: bytes) -> None:
        nonlocal map_blocked
        if path == map_path:
            map_blocked = True
            raise PermissionError("test map write failed")
        write(path, data)

    def fail_map_reread(path: Path) -> bytes:
        if path == map_path and map_blocked:
            raise PermissionError("test map is no longer readable")
        return read(path)

    monkeypatch.setattr(new, "atomic_write_bytes", fail_map_write)
    monkeypatch.setattr(Path, "read_bytes", fail_map_reread)
    assert new.main(["command", "ping"], root) == 2
    assert index.read_bytes() == previous_index
    assert not index.with_name("ping.md").exists()


def test_map_check_diagnoses_misplaced_verify_without_decoding(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-checks-verify-location-first"""
    root = _tooled(tmp_path, FEATURE.replace(f'verify = "{VERIFY}"', 'verify = "docs/SEARCH.md"'))
    (root / "docs/SEARCH.md").write_bytes(b"\xff")

    try:
        found = _problems(root)
    except UnicodeDecodeError:
        found = []
    assert any("verify `docs/SEARCH.md` is not a file" in line for line in found)


def test_map_check_accepts_prose_that_mentions_the_marker(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-recognizes-scaffold-markers"""
    root = _tooled(tmp_path, FEATURE.replace("Find things.", "Explain the FILL IN marker."))
    verify = (root / INDEX).with_name("search.md")
    verify.write_text(verify.read_text(encoding="utf-8") + "\nThe `FILL IN` marker denotes a stub.\n", encoding="utf-8")

    assert _problems(root) == []


def test_map_check_refuses_an_indented_scaffold_command(tmp_path: Path) -> None:
    """red_proofs.toml#feature-map-indented-scaffold-marker"""
    root = _tooled(tmp_path)
    (root / VERIFY).write_text("# Search\n\n```verify\n    FILL IN: a real command\n```\n", encoding="utf-8")

    assert any("still holds the placeholder FILL IN" in line for line in _problems(root))


def test_check_preserves_non_ascii_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-check-decodes-child-output"""
    root = _tooled(tmp_path)
    diagnostic = "docs/caf\u00e9.md: broken link; fix: correct the link"
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    monkeypatch.setattr(check, "PAGES", {})
    monkeypatch.setattr(check, "INDEPENDENT", {})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 1, diagnostic))

    assert check.failures(root) == [f"doc check: {diagnostic}"]


def test_check_launcher_reports_diagnostics_to_ascii_stdout(tmp_path: Path) -> None:
    """red_proofs.toml#contract-check-narrow-stdout"""
    root = _tooled(tmp_path)
    shutil.copy(REPO / "scripts/check", root / "scripts/check")
    shutil.copy(REPO / "scripts/contract_check.py", root / "scripts/contract_check.py")
    diagnostic = "docs/\u914d\u7f6e.md: broken link; fix: correct the link"
    (root / "scripts/check_docs.py").write_text(f"print({diagnostic!r})\nraise SystemExit(1)\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-B", "scripts/check"], cwd=root, capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "ascii:strict"}, text=True, encoding="ascii",
    )

    assert result.returncode == 1
    assert diagnostic.encode("ascii", "backslashreplace").decode("ascii") in result.stdout
    assert "UnicodeEncodeError" not in result.stderr


def test_check_rewrites_the_page_and_passes_a_clean_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-check-rewrites-the-page"""
    root = _tooled(tmp_path)
    (root / fmap.OUTPUT).write_text("stale\n", encoding="utf-8")
    monkeypatch.setattr(check, "PAGES", {"map check": ["tools/feature_map.py"]})
    monkeypatch.setattr(check, "INDEPENDENT", {"fake": (_checker(tmp_path, "fake", 0, "clean"), "unused")})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 0, "clean"))
    assert check.failures(root) == []
    features, kinds = fmap.load(root)
    assert (root / fmap.OUTPUT).read_text(encoding="utf-8") == fmap.render(features, kinds)


def test_check_names_a_fix_for_every_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#contract-check-names-each-fix"""
    root = _tooled(tmp_path, FEATURE.replace('change = ["docs/SEARCH.md"]', 'change = ["docs/SEARCH.md", "docs/GONE.md"]'))
    monkeypatch.setattr(check, "PAGES", {"map check": ["tools/feature_map.py"]})
    monkeypatch.setattr(check, "INDEPENDENT", {"fake": (_checker(tmp_path, "fake", 1, "fake.py:3 escape-note"), "do the work")})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 1, "README.md: broken link (X.md); fix: point it at X"))
    assert check.failures(root) == [
        "map check: search: change `docs/GONE.md` does not exist; fix: correct the path, or remove the item",
        "doc check: README.md: broken link (X.md); fix: point it at X",
        "fake: fake.py:3 escape-note",
        "fake: failed (its output is above); fix: do the work",
    ]
    assert check.main(root) == 1


def test_a_check_whose_tool_is_missing_is_named_and_the_others_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """red_proofs.toml#contract-check-names-a-missing-tool"""
    root = _tooled(tmp_path)
    monkeypatch.setattr(check, "PAGES", {})
    monkeypatch.setattr(check, "ADVISORY", {})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 0, "clean"))
    monkeypatch.setattr(check, "INDEPENDENT", {
        "absent": (_checker(tmp_path, "absent", 1, "ran without its tool"), "unused"),
        "present": (_checker(tmp_path, "present", 1, "a.py:1 bad"), "repair it"),
    })
    monkeypatch.setattr(check, "REQUIRES", {"absent": ("no_such_module", "analysis")})
    assert check.failures(root) == ["present: a.py:1 bad", "present: failed (its output is above); fix: repair it"]
    assert "note: absent not checked: no_such_module is not installed" in capsys.readouterr().out


def test_an_advisory_check_prints_a_note_and_does_not_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The owner can approve a ratchet rise with a label, which a local run cannot see.
    red_proofs.toml#contract-check-advisory-is-reported"""
    root = _tooled(tmp_path)
    monkeypatch.setattr(check, "PAGES", {})
    monkeypatch.setattr(check, "INDEPENDENT", {})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 0, "clean"))
    monkeypatch.setattr(check, "ADVISORY", {
        "ratchet rise": _checker(tmp_path, "rise", 1, "x.json: f: 1 -> 2"),
        "quiet": _checker(tmp_path, "quiet", 0, "nothing to say"),
    })
    assert check.failures(root) == []
    out = capsys.readouterr().out
    assert "note: ratchet rise: x.json: f: 1 -> 2" in out
    assert "nothing to say" not in out


def test_a_shallow_clone_leaves_the_citations_to_ci(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The nightly verify walk checks out one commit, where the citation check can only refuse.
    red_proofs.toml#contract-check-shallow-clone"""
    root = _tooled(tmp_path)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                    "commit", "-q", "--allow-empty", "-m", "second"], cwd=root, check=True)
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", root.as_uri(), str(shallow)], check=True)
    monkeypatch.setattr(check, "PAGES", {})
    monkeypatch.setattr(check, "ADVISORY", {})
    monkeypatch.setattr(check, "DOCS", _checker(tmp_path, "docs", 0, "clean"))
    monkeypatch.setattr(check, "INDEPENDENT", {"citations": (_checker(tmp_path, "cite", 1, "shallow"), "unused")})
    assert check.failures(shallow) == []
    assert "note: citations not checked: a shallow clone" in capsys.readouterr().out
    assert check.failures(root) == ["citations: shallow", "citations: failed (its output is above); fix: unused"]


def test_every_check_script_ci_runs_is_in_the_local_command() -> None:
    """A gate that only CI runs is found after the push. The three left out need the private deny
    list, one environment per extra, and requirements files an ordinary change does not touch.
    red_proofs.toml#contract-check-covers-ci-scripts"""
    workflow = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    in_ci = set(re.findall(r"python (scripts/check_\w+\.py)", workflow))
    commands = [*check.PAGES.values(), check.DOCS, *check.ADVISORY.values(),
                *(args for args, _fix in check.INDEPENDENT.values())]
    assert in_ci - {arg for args in commands for arg in args} == {
        "scripts/check_public_tree.py", "scripts/check_optional_imports.py", "scripts/check_requirements_hashes.py",
    }


def test_every_tool_ci_runs_is_run_the_same_way_locally() -> None:
    """red_proofs.toml#contract-check-runs-ci-tool-commands"""
    workflow = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    in_ci = set(re.findall(r"run: (?:python -m )?((?:ruff|vulture|deptry|lint-imports)\b.*)", workflow))
    commands = [args for args, _fix in check.INDEPENDENT.values()]
    local = {" ".join(args[1:]) for args in commands if args[0] == "-m"}
    if ["-c", "from importlinter.cli import lint_imports_command; lint_imports_command()"] in commands:
        local.add("lint-imports")
    assert local == in_ci


def test_new_launcher_preserves_the_map_and_writes_the_index(tmp_path: Path) -> None:
    """red_proofs.toml#contract-new-launches and red_proofs.toml#contract-new-preserves-toml."""
    formatted = FEATURE.replace('id = "search"', "id  =  'search'").replace(
        'change = ["docs/SEARCH.md"]', 'change = [\n\n    "docs/SEARCH.md",\n]'
    )
    root = _tooled(tmp_path, formatted)
    index = root / INDEX
    index.write_text(index.read_text(encoding="utf-8").replace("- [search]", "* [search]"), encoding="utf-8")
    shutil.copy(REPO / "scripts/new", root / "scripts/new")
    shutil.copy(REPO / "scripts/contract_new.py", root / "scripts/contract_new.py")
    shutil.copy(REPO / "recall/atomic_write.py", root / "recall/atomic_write.py")
    shutil.copy(REPO / "recall/state_dir.py", root / "recall/state_dir.py")
    (root / "recall/wizard").mkdir()
    shutil.copy(REPO / "recall/wizard/config_lock.py", root / "recall/wizard/config_lock.py")

    result = subprocess.run(
        [sys.executable, "-B", "scripts/new", "command", "ping"],
        cwd=root, capture_output=True, text=True, encoding="utf-8",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    parsed = tomllib.loads((root / fmap.SOURCE).read_text(encoding="utf-8"))
    assert [feature["id"] for feature in parsed["feature"]] == ["search", "ping"]
    assert (root / INDEX).with_name("ping.md").is_file()
    assert "* [ping](ping.md)" in index.read_text(encoding="utf-8")
