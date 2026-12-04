"""`scripts/release.py`: the bump, and every precondition that stops a bad one.

The script's whole value is that it refuses. A bumper that always bumps is barely better than
`sed`, because the failures worth preventing are not "I mistyped the number", they are "I released
a version PyPI already has", "I released from a feature branch", and "I bumped six of seven files".
So most of this file is about refusals.

⚠️ **These tests never touch the repository's own files.** Every one copies the version sites into
`tmp_path` and points the module at that. A test that exercised a bumper in place would rewrite the
version of the checkout running it, and a failure partway through would leave it half-bumped.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

import release  # noqa: E402  # imported after scripts/ is put on sys.path

REPO = pathlib.Path(__file__).resolve().parent.parent
LITE_INSTALL_EXAMPLES = {
    "README.md": 1,
    "docs/LITE.md": 2,
    "directory-plugin/README.md": 1,
    "directory-plugin/skills/install-re-call/SKILL.md": 2,
    "context7.json": 1,
    "site/llms.txt": 1,
    "site/start.html": 3,
}

#: git with a throwaway identity and no signing, for commits inside the sandbox.
GIT = ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false"]


@pytest.fixture
def sandbox(tmp_path, monkeypatch) -> pathlib.Path:
    """A throwaway tree holding real copies of every version site, in a real git repository.

    Real copies rather than fixtures, because the patterns in `SITES` are matched against the exact
    syntax these files use, and a hand-written stand-in would let a pattern rot while the test kept
    passing against the shape it was written for.
    """
    for relative in {site.path for site in release.SITES} | LITE_INSTALL_EXAMPLES.keys():
        source = REPO / relative
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [999.0.0] - 2026-01-01\n\n- a section for the target version\n",
        encoding="utf-8",
        newline="\n",
    )

    def _git(*args: str) -> None:
        subprocess.run([*GIT, *args], cwd=tmp_path, check=True, capture_output=True, text=True)

    _git("init", "-q", "-b", "master", ".")
    _git("commit", "-q", "--allow-empty", "-m", "base")

    monkeypatch.setattr(release, "REPO", tmp_path)
    return tmp_path


def _version_of(sandbox: pathlib.Path, path: str) -> str:
    document = json.loads((sandbox / path).read_text(encoding="utf-8"))
    return document.get("version") or document["plugins"][0]["version"]


# --------------------------------------------------------------------------------------------
# The bump itself.
# --------------------------------------------------------------------------------------------


def test_apply_bumps_every_site_including_the_pin(sandbox) -> None:
    """⛔ `server.json` carries the version THREE times and only two are `"version":` keys.

    The third is the package pin inside `runtimeArguments`. Missing it publishes a registry entry
    that advertises the new version while telling every client to install the previous one, which
    is the silent version skew `recall/wizard/stack.py` documents at length. The first draft of the
    script did exactly that, and `test_the_bumper_recognises_the_version_actually_in_each_file`
    caught it on the occurrence count.
    """
    release.apply("1.2.3")

    server = (sandbox / "server.json").read_text(encoding="utf-8")
    assert server.count('"version": "1.2.3"') == 2
    assert "recall-rag[mcp,fastembed]==1.2.3" in server
    assert "0.9" not in server, "an old version survived somewhere in server.json"

    assert 'version = "1.2.3"' in (sandbox / "pyproject.toml").read_text(encoding="utf-8")
    assert '__version__ = "1.2.3"' in (sandbox / "recall/__init__.py").read_text(encoding="utf-8")
    assert "version: 1.2.3" in (sandbox / "CITATION.cff").read_text(encoding="utf-8")
    assert _version_of(sandbox, "plugin/.claude-plugin/plugin.json") == "1.2.3"
    assert _version_of(sandbox, ".claude-plugin/marketplace.json") == "1.2.3"


def test_the_bumped_files_are_still_valid_json(sandbox) -> None:
    """A regex bump that breaks the syntax is worse than no bump: it fails at publish time."""
    release.apply("1.2.3")
    for site in release.SITES:
        if site.path.endswith(".json"):
            json.loads((sandbox / site.path).read_text(encoding="utf-8"))


def test_apply_writes_lf_endings(sandbox) -> None:
    """This repository pins LF in every writer. A platform newline rewrites every line."""
    release.apply("1.2.3")
    for site in release.SITES:
        assert b"\r\n" not in (sandbox / site.path).read_bytes(), site.path


def test_a_bump_does_not_touch_prose_versions(sandbox) -> None:
    """⚠️ A bare version in prose is a historical measurement, not a declaration.

    `recall/wizard/stack.py` is full of them, and rewriting one falsifies a record of what was
    measured. The patterns are anchored on surrounding syntax for exactly this reason.
    """
    note = sandbox / "recall" / "__init__.py"
    original = note.read_text(encoding="utf-8")
    note.write_text(
        original + '\n# Measured on 0.9.8: the installer could not open its own window.\n',
        encoding="utf-8",
        newline="\n",
    )

    release.apply("1.2.3")
    after = note.read_text(encoding="utf-8")
    assert "Measured on 0.9.8" in after, "a prose version was rewritten"
    assert '__version__ = "1.2.3"' in after


# --------------------------------------------------------------------------------------------
# The refusals, which are the point.
# --------------------------------------------------------------------------------------------


def test_refuses_a_version_that_is_not_x_y_z(sandbox) -> None:
    with pytest.raises(release.Refusal, match="X.Y.Z"):
        release.check_preconditions("0.9.9rc1", allow_dirty=True)


def test_refuses_going_backwards(sandbox) -> None:
    """⛔ PyPI refuses a version it has seen, and it refuses it AFTER the tag exists.

    So the failure lands with a tag pushed, a GitHub Release possibly created, and nothing on PyPI.
    """
    with pytest.raises(release.Refusal, match="not greater"):
        release.check_preconditions("0.0.1", allow_dirty=True)


def test_refuses_the_version_already_declared(sandbox) -> None:
    current = release.current_version()
    with pytest.raises(release.Refusal, match="already says"):
        release.check_preconditions(current, allow_dirty=True)


def test_refuses_when_the_tag_already_exists(sandbox) -> None:
    """Re-cutting an existing tag is how a published version gets re-pointed at different code."""
    subprocess.run(
        [*GIT, "tag", "v999.0.0"],
        cwd=sandbox,
        check=True,
        capture_output=True,
    )
    with pytest.raises(release.Refusal, match="already exists"):
        release.check_preconditions("999.0.0", allow_dirty=True)


def test_refuses_a_dirty_tree_unless_told_otherwise(sandbox) -> None:
    """A release commit should contain the bump and nothing else."""
    (sandbox / "stray.txt").write_text("uncommitted", encoding="utf-8")

    with pytest.raises(release.Refusal, match="dirty"):
        release.check_preconditions("999.0.0", allow_dirty=False)

    assert release.check_preconditions("999.0.0", allow_dirty=True) is not None


def test_refuses_without_a_changelog_section(sandbox) -> None:
    """`release.yml` builds the GitHub Release body from it, falling back to generated notes."""
    (sandbox / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8", newline="\n")
    with pytest.raises(release.Refusal, match="CHANGELOG"):
        release.check_preconditions("999.0.0", allow_dirty=True)


def test_refuses_a_breaking_change_shipped_as_a_patch_bump(sandbox) -> None:
    """A BREAKING note under [Unreleased] plus a patch bump is refused: pre-1.0 the break goes
    in the MINOR, or the registry pin ships it to clients disguised as a patch."""
    current = release.current_version()  # 0.9.8 from the copied pyproject
    major, minor, patch = (int(p) for p in current.split("."))
    patch_bump = f"{major}.{minor}.{patch + 1}"
    (sandbox / "CHANGELOG.md").write_text(
        f"# Changelog\n\n## [Unreleased]\n\n### Security\n\n* **BREAKING: a scope now required.**\n\n"
        f"## [{patch_bump}] - 2026-01-01\n\n- the section\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(release.Refusal, match="BREAKING"):
        release.check_preconditions(patch_bump, allow_dirty=True)

    # The same BREAKING note is fine on a minor bump.
    minor_bump = f"{major}.{minor + 1}.0"
    (sandbox / "CHANGELOG.md").write_text(
        f"# Changelog\n\n## [Unreleased]\n\n### Security\n\n* **BREAKING: a scope now required.**\n\n"
        f"## [{minor_bump}] - 2026-01-01\n\n- the section\n",
        encoding="utf-8",
        newline="\n",
    )
    assert release.check_preconditions(minor_bump, allow_dirty=True) is not None


def _fragments(sandbox: pathlib.Path, **entries: str) -> None:
    """Write `changelog.d/<name>` files, and a changelog holding only the pointer under Unreleased."""
    (sandbox / "changelog.d").mkdir(exist_ok=True)
    (sandbox / "changelog.d" / "README.md").write_text("# Changelog fragments\n", encoding="utf-8")
    for name, text in entries.items():
        (sandbox / "changelog.d" / name.replace("_", ".")).write_text(text, encoding="utf-8", newline="\n")
    (sandbox / "CHANGELOG.md").write_text(
        f"# Changelog\n\n## [Unreleased]\n\n{release.changelog_fragments.POINTER}\n\n"
        "## [0.0.1] (2026-01-01)\n\n### Added\n\n* the first release\n",
        encoding="utf-8",
        newline="\n",
    )
    subprocess.run(["git", "add", "changelog.d"], cwd=sandbox, check=True, capture_output=True)
    subprocess.run(
        [*GIT, "commit", "-q", "-m", "fragments"],
        cwd=sandbox, check=True, capture_output=True,
    )


def test_a_fragment_git_cannot_restore_refuses_the_release_even_when_dirty(sandbox) -> None:
    """red_proofs.toml#release-uncommitted-fragment-folded"""
    _fragments(sandbox, a_added_md="* a added\n")
    (sandbox / "changelog.d" / "b.fixed.md").write_text("* b fixed\n", encoding="utf-8", newline="\n")
    with pytest.raises(release.Refusal, match="b.fixed.md"):
        release.check_preconditions("999.0.0", allow_dirty=True)

    (sandbox / "changelog.d" / "b.fixed.md").unlink()
    (sandbox / "changelog.d" / "a.added.md").write_text("* a added, edited\n", encoding="utf-8", newline="\n")
    with pytest.raises(release.Refusal, match="a.added.md"):
        release.check_preconditions("999.0.0", allow_dirty=True)


def test_a_fragment_committed_as_a_symbolic_link_refuses_the_release(sandbox) -> None:
    """red_proofs.toml#release-linked-fragment-folded"""
    _fragments(sandbox, a_added_md="* a added\n")
    (sandbox / "outside.md").write_text("* text from outside changelog.d\n", encoding="utf-8", newline="\n")
    blob = subprocess.run([*GIT, "hash-object", "-w", "--stdin"], cwd=sandbox, input="../outside.md",
                          check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run([*GIT, "update-index", "--cacheinfo", f"120000,{blob},changelog.d/a.added.md"],
                   cwd=sandbox, check=True, capture_output=True)
    subprocess.run([*GIT, "add", "outside.md"], cwd=sandbox, check=True, capture_output=True)
    subprocess.run([*GIT, "commit", "-q", "-m", "link"], cwd=sandbox, check=True, capture_output=True)
    # The tree must hold what a checkout of that commit holds, or the uncommitted-change refusal
    # answers first: a real link where the platform makes links, the target path where it does not.
    (sandbox / "changelog.d" / "a.added.md").unlink()
    subprocess.run([*GIT, "checkout", "--", "changelog.d/a.added.md"], cwd=sandbox, check=True,
                   capture_output=True)
    with pytest.raises(release.Refusal, match="symbolic links"):
        release.check_preconditions("999.0.0", allow_dirty=True)


def test_an_entry_or_no_heading_under_unreleased_refuses_the_release(sandbox) -> None:
    """red_proofs.toml#release-unreleased-entry-left-out"""
    _fragments(sandbox, a_added_md="* a added\n")
    changelog = sandbox / "CHANGELOG.md"
    pointer = release.changelog_fragments.POINTER
    text = changelog.read_text(encoding="utf-8")
    changelog.write_text(text.replace(pointer, f"{pointer}\n\n* written by hand"), encoding="utf-8")
    with pytest.raises(release.Refusal, match="pointer line"):
        release.check_preconditions("999.0.0", allow_dirty=True)

    changelog.write_text(text.replace("## [Unreleased]", "## Unreleased"), encoding="utf-8")
    with pytest.raises(release.Refusal, match="missing"):
        release.check_preconditions("999.0.0", allow_dirty=True)


def test_a_fragment_that_cannot_be_deleted_leaves_the_changelog_unwritten(sandbox, monkeypatch) -> None:
    """red_proofs.toml#release-fold-writes-before-deleting"""
    _fragments(sandbox, a_added_md="* a added\n", b_fixed_md="* b fixed\n")
    before = (sandbox / "CHANGELOG.md").read_text(encoding="utf-8")
    unlink = pathlib.Path.unlink

    def locked(path: pathlib.Path, missing_ok: bool = False) -> None:
        if path.name == "b.fixed.md":
            raise PermissionError(f"{path.name} is open elsewhere")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(pathlib.Path, "unlink", locked)
    with pytest.raises(PermissionError):
        release.changelog_fragments.fold(sandbox, "## [999.0.0] (2026-01-02)")
    assert (sandbox / "CHANGELOG.md").read_text(encoding="utf-8") == before


def test_apply_folds_the_fragments_into_the_version_section(sandbox) -> None:
    """red_proofs.toml#release-fragments-section-order and red_proofs.toml#release-fragments-kept-after-fold"""
    _fragments(
        sandbox,
        b_fixed_md="* b fixed\n",
        c_added_md="* c added\n",
        a_added_md="* a added\n",
        z_upgrade_md="* z upgrade\n",
    )
    assert release.check_preconditions("999.0.0", allow_dirty=True) is not None

    changed = release.apply("999.0.0")

    text = (sandbox / "CHANGELOG.md").read_text(encoding="utf-8")
    new = text[text.index("## [999.0.0]") : text.index("## [0.0.1]")]
    assert new.split("\n\n")[1:] == [
        "### Upgrade notes", "* z upgrade", "### Added", "* a added", "* c added", "### Fixed", "* b fixed", ""
    ]
    assert text.index(release.changelog_fragments.POINTER) < text.index("## [999.0.0]")
    assert sorted(p.name for p in (sandbox / "changelog.d").iterdir()) == ["README.md"]
    assert "CHANGELOG.md" in changed and "changelog.d/a.added.md" in changed


def test_a_site_that_refuses_leaves_the_fragments_in_place(sandbox) -> None:
    """red_proofs.toml#release-fragments-folded-before-the-bump"""
    _fragments(sandbox, a_added_md="* a added\n")
    changelog = (sandbox / "CHANGELOG.md").read_text(encoding="utf-8")
    server = sandbox / "server.json"
    document = json.loads(server.read_text(encoding="utf-8"))
    del document["version"]
    server.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")

    with pytest.raises(release.Refusal, match="matched"):
        release.apply("999.0.0")

    assert (sandbox / "changelog.d" / "a.added.md").is_file()
    assert (sandbox / "CHANGELOG.md").read_text(encoding="utf-8") == changelog


def test_a_breaking_fragment_refuses_a_patch_bump(sandbox) -> None:
    """red_proofs.toml#release-breaking-fragment-ignored"""
    major, minor, patch = (int(p) for p in release.current_version().split("."))
    _fragments(sandbox, scope_security_md="* **BREAKING: a scope now required.**\n")
    with pytest.raises(release.Refusal, match="BREAKING"):
        release.check_preconditions(f"{major}.{minor}.{patch + 1}", allow_dirty=True)
    assert release.check_preconditions(f"{major}.{minor + 1}.0", allow_dirty=True) is not None


def test_a_misnamed_fragment_refuses_the_release(sandbox) -> None:
    """red_proofs.toml#release-misnamed-fragment-dropped"""
    _fragments(sandbox, scope_misc_md="* lost\n")
    with pytest.raises(release.Refusal, match="scope.misc.md: not named"):
        release.check_preconditions("999.0.0", allow_dirty=True)


def test_fragments_and_a_written_section_together_are_refused(sandbox) -> None:
    """red_proofs.toml#release-fragments-beside-a-section-accepted"""
    _fragments(sandbox, a_added_md="* a added\n")
    changelog = sandbox / "CHANGELOG.md"
    changelog.write_text(changelog.read_text(encoding="utf-8") + "\n## [999.0.0] (2026-01-02)\n\n* x\n", encoding="utf-8")
    with pytest.raises(release.Refusal, match="already has"):
        release.check_preconditions("999.0.0", allow_dirty=True)


def test_a_non_master_branch_is_a_note_and_not_a_refusal(sandbox) -> None:
    """⚠️ Deliberately advisory. A hotfix cut from a branch is legitimate, and refusing it would
    make the script something you work around rather than something you use."""
    subprocess.run(["git", "checkout", "-q", "-b", "hotfix"], cwd=sandbox, check=True,
                   capture_output=True)
    notes = release.check_preconditions("999.0.0", allow_dirty=True)
    assert any("master" in note for note in notes)


def test_a_site_whose_shape_changed_is_refused_not_skipped(sandbox) -> None:
    """⛔ The failure this script exists to prevent is a PARTIAL bump.

    So a file that no longer matches its expected occurrence count stops the release rather than
    being quietly left behind at the old version.
    """
    server = sandbox / "server.json"
    document = json.loads(server.read_text(encoding="utf-8"))
    del document["version"]
    server.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")

    with pytest.raises(release.Refusal, match="matched"):
        release.plan("1.2.3")


def test_a_site_carrying_two_different_versions_is_refused(sandbox) -> None:
    """Already-drifted files are the input this script is most likely to meet, and bumping one of
    two mismatched values would hide the drift rather than fix it."""
    server = sandbox / "server.json"
    server.write_text(
        server.read_text(encoding="utf-8").replace('"version": "', '"version": "9.', 1),
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(release.Refusal, match="several versions"):
        release.plan("1.2.3")


# --------------------------------------------------------------------------------------------
# The output, which crashed a real run after the files were already written.
# --------------------------------------------------------------------------------------------


def test_the_cli_prints_its_closing_advice_on_a_cp1252_console(sandbox, tmp_path) -> None:
    """⛔ It did not, and it failed at the worst possible moment.

    The closing advice carries a `⚠️`. A Windows console is cp1252, so `print` raised
    `UnicodeEncodeError` with seven files already bumped and the tag instructions never shown: a
    traceback that reads as though the bump itself failed.

    Run in a subprocess with `PYTHONIOENCODING=cp1252`, because the encoding is a property of the
    interpreter's streams and cannot be faked convincingly in-process.

    ⚠️ **`--apply` is load-bearing, and the first version of this test omitted it.** The closing
    advice is only printed on the apply path, so a dry run never reaches the character that
    crashes. Removing the `reconfigure` from the script left this test green, which is the
    "guard that cannot fail" this repository has a name for. Caught by mutation.

    ⛔ **The script is COPIED into the sandbox and run from there**, because `release.py` resolves
    `REPO` from its own `__file__`. Running the repository's copy with `cwd=sandbox` would have
    bumped this checkout's real version files the moment `--apply` was added.

    Red proof for the Lite examples: against release.SITES at e79ef9dea, the CLI updated
    pyproject.toml but the README.md command still held the old floor, failing the count assertion.
    """
    import os
    import shutil

    (sandbox / "scripts").mkdir(exist_ok=True)
    shutil.copy(REPO / "scripts" / "release.py", sandbox / "scripts" / "release.py")
    shutil.copy(REPO / "scripts" / "changelog_fragments.py", sandbox / "scripts" / "changelog_fragments.py")

    result = subprocess.run(
        [sys.executable, "scripts/release.py", "999.0.0", "--allow-dirty", "--apply"],
        cwd=sandbox,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )

    assert "UnicodeEncodeError" not in (result.stderr or ""), result.stderr
    assert result.returncode == 0, result.stderr
    # The advice actually printed, rather than the process merely surviving.
    assert "permanent" in result.stdout
    # And it really did apply, so the crash path was genuinely exercised.
    assert 'version = "999.0.0"' in (sandbox / "pyproject.toml").read_text(encoding="utf-8")
    for relative, count in LITE_INSTALL_EXAMPLES.items():
        example = (sandbox / relative).read_text(encoding="utf-8").replace("&gt;", ">")
        assert example.count("recall-rag[fastembed,mcp]>=999.0.0") == count, relative
    # ...in the sandbox ONLY. This assertion is the one that would have caught the copy running
    # against the real checkout, which is a failure a passing test would otherwise have hidden.
    assert 'version = "999.0.0"' not in (REPO / "pyproject.toml").read_text(encoding="utf-8")


def test_a_fold_that_fails_part_way_prints_the_recovery_and_exits_1(sandbox, monkeypatch, capsys) -> None:
    """red_proofs.toml#release-failed-fold-escapes-main"""
    _fragments(sandbox, a_added_md="* a added\n")

    def locked(root: pathlib.Path, heading: str) -> list[str]:
        raise PermissionError("changelog.d/a.added.md is open elsewhere")

    monkeypatch.setattr(release.changelog_fragments, "fold", locked)
    try:
        code = release.main(["999.0.0", "--apply", "--allow-dirty"])
    except PermissionError:
        code = None
    assert code == 1
    assert "git checkout -- ." in capsys.readouterr().err


def test_the_dry_run_writes_nothing(sandbox, capsys) -> None:
    """The default has to be safe: a bumper whose default mutates is one you run once by accident."""
    before = {site.path: (sandbox / site.path).read_bytes() for site in release.SITES}

    assert release.main(["999.0.0", "--allow-dirty"]) == 0

    for path, content in before.items():
        assert (sandbox / path).read_bytes() == content, f"{path} changed during a dry run"
    assert "Nothing written" in capsys.readouterr().out
