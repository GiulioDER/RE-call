"""Where a PostgreSQL stating rule says a source is: `recall.stated_facts._location`. No database.

On PostgreSQL a `RECALL_STATED_FACT_SOURCES` prefix names a place and is matched against each
memo's source (`StatingRule.by_source`), so the comparison must read a `file://` URI exactly as
the reader does (`recall.object_access.local_path_for`) and must not let a path's spelling move it
under a prefix. Review of PR 935, finding 4 (2026-10-18). Each test's red proof is in its docstring.
"""

from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

import pytest

from recall.stated_facts import StatingRule, _source_prefixes


def test_l1_a_file_uri_keeps_its_host() -> None:
    """Node tests/test_stated_facts_locations.py::test_l1_a_file_uri_keeps_its_host.

    `_location` dropped a file URI's authority, so `file://nas1/share/memory/door.md` compared as
    the local path `/share/memory/door.md` and the prefix `/share/memory` admitted a file on
    another host. Red against b7f5d9c03, the unchanged `_location` (recall/stated_facts.py):
    fails on "a file on another host was admitted as local".
    """
    rule = StatingRule(prefixes=("/share/memory",), tenant="t", by_source=True)
    assert not rule.admits("door.md", "file://nas1/share/memory/door.md"), "a file on another host was admitted as local"


def test_l2_a_source_cannot_climb_out_of_an_admitted_prefix() -> None:
    """Node tests/test_stated_facts_locations.py::test_l2_a_source_cannot_climb_out_of_an_admitted_prefix.

    The prefix test compared unnormalised paths, so `/srv/root/memory/../docs/x.md`, a file in
    `docs/`, started with the admitted `/srv/root/memory/`. Red against b7f5d9c03, the unchanged
    `_location` (recall/stated_facts.py): fails on "a source outside the prefix was admitted by
    its spelling". The last assertion is a control that passes before and after.
    """
    rule = StatingRule(prefixes=("/srv/root/memory",), tenant="t", by_source=True)
    for source in ("/srv/root/memory/../docs/x.md", "file:///srv/root/memory/../docs/x.md"):
        assert not rule.admits("x.md", source), f"a source outside the prefix was admitted by its spelling: {source}"
    assert rule.admits("x.md", "/srv/root/memory/./x.md")


@pytest.mark.skipif(sys.platform != "win32", reason="a drive letter in a file URI is a Windows path")
def test_l3_on_windows_a_path_prefix_admits_the_file_uri_of_its_memo(tmp_path: Path) -> None:
    """Node tests/test_stated_facts_locations.py::test_l3_on_windows_a_path_prefix_admits_the_file_uri_of_its_memo.

    `urlsplit` gives `file:///C:/x` the path `/C:/x`, while a path prefix resolves to `C:/x`, so on
    Windows no path prefix ever admitted the `as_uri()` sources desktop ingest and manifests store,
    and nothing stated, silently. Red on win32 against b7f5d9c03, the unchanged `_location`
    (recall/stated_facts.py): fails on "a path prefix refused the as_uri() source of its own memo".
    Skipped elsewhere, where the two spellings already agree.
    """
    memo = tmp_path / "memory" / "door.md"
    memo.parent.mkdir()
    memo.write_text("x", encoding="utf-8")
    rule = StatingRule(prefixes=_source_prefixes([str(tmp_path / "memory")], {}), tenant="t", by_source=True)
    assert rule.admits("door.md", memo.resolve().as_uri()), "a path prefix refused the as_uri() source of its own memo"
    assert rule.admits("door.md", str(memo.resolve()))


def test_l4_a_file_uri_uses_the_shared_object_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Node tests/test_stated_facts_locations.py::test_l4_a_file_uri_uses_the_shared_object_decoder.

    test_l3 proves the drive-letter case on win32 only, and CI runs Linux, so nothing there would
    notice `_location` decoding file URIs itself again. A spy stands in for
    `recall.object_access.local_path_for` and answers a path no other decoder could produce, so this
    holds on every platform. Review of PR 946, finding 4. Red, mutation of `_location`'s file
    branch (recall/uploads.py) back to `return _fold(unquote(parts.path))`: fails on "a file
    URI was not decoded by recall.object_access.local_path_for".
    """
    from recall import object_access

    seen: list[str] = []

    def spy(uri: str) -> PurePosixPath:
        seen.append(uri)
        return PurePosixPath("/decoded/by/object-access/door.md")

    monkeypatch.setattr(object_access, "local_path_for", spy)
    rule = StatingRule(prefixes=("/decoded/by/object-access",), tenant="t", by_source=True)
    assert rule.admits("door.md", "file:///elsewhere/door.md"), "a file URI was not decoded by recall.object_access.local_path_for"
    assert seen == ["file:///elsewhere/door.md"]


def test_l5_an_object_key_is_compared_as_written() -> None:
    """Node tests/test_stated_facts_locations.py::test_l5_an_object_key_is_compared_as_written.

    In an object store `..` and `//` are characters of a key, not path steps: `memory/../x.md` is
    an object under `memory/`. Folding it as a path moved it out of the prefix that names it, and
    moved `memory/../docs/x.md` into a `docs` prefix that does not. Review of PR 946, finding 8.
    Red against cd93af5fc, the folding `_location` (recall/stated_facts.py): fails on "an object
    key under the prefix was refused after folding".
    """
    memory = StatingRule(prefixes=("s3://bucket/memory",), tenant="t", by_source=True)
    assert memory.admits("x.md", "s3://bucket/memory/../x.md"), "an object key under the prefix was refused after folding"
    docs = StatingRule(prefixes=("s3://bucket/docs",), tenant="t", by_source=True)
    assert not docs.admits("x.md", "s3://bucket/memory/../docs/x.md"), "an object key outside the prefix was admitted after folding"


def test_l6_a_symlinked_absolute_prefix_is_named_in_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Node tests/test_stated_facts_locations.py::test_l6_a_symlinked_absolute_prefix_is_named_in_a_warning.

    CCA CODE-008 (facts deferred pass, PR 1176; owner decision 2026-11-18: warn, do not widen).
    An absolute prefix is matched after its symlinks resolve, so memos stored under the link's own
    path state nothing, and nothing said so. The rule must keep matching the resolved path (no
    widening) and log a warning naming both paths; a prefix that names its folder directly logs
    nothing (the control).

    Red proof (2026-11-18): with the warning in `_source_prefixes.local` (recall/stated_facts.py)
    removed, this test failed with "a symlinked prefix resolved elsewhere without a warning".
    """
    import logging

    target = tmp_path / "data" / "team"
    target.mkdir(parents=True)
    link = tmp_path / "srv-team"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this platform cannot create a symlink without privileges")

    with caplog.at_level(logging.WARNING, logger="recall.stated_facts"):
        prefixes = _source_prefixes([str(link)], {})
    assert prefixes == (target.resolve().as_posix(),), "the prefix is no longer matched on its resolved path"
    rule = StatingRule(prefixes=prefixes, tenant="t", by_source=True)
    assert not rule.admits("door.md", f"{link.as_posix()}/door.md"), "admission was widened to the link's own path"
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(link.as_posix() in m and target.resolve().as_posix() in m for m in warned), (
        "a symlinked prefix resolved elsewhere without a warning"
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="recall.stated_facts"):
        _source_prefixes([str(target.resolve())], {})
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], "a direct prefix was warned about"
