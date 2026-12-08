from __future__ import annotations

import base64
import json
import os
import threading
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

import pytest

import recall.desktop.profiles as profiles
from recall.desktop.models import RuntimeMode, RuntimeProfile, SourceCategory, SourceSelection
from recall.desktop.runtime import DockerRuntime, RuntimeErrorBase, VpsMcpRuntime, create_runtime
from recall.desktop.sources import (
    classify,
    collect_files,
    default_scan_roots,
    display_type,
    scan_files,
)
from recall.desktop.updates import is_newer
from recall.desktop.uploads import UploadError, stage_uploads


class FakeGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def call(self, name: str, arguments: dict):
        self.calls.append((name, arguments))
        if name == "recall_stats":
            return {"chunks": 3, "stale": False}
        if name == "recall_ingest":
            return {"job_id": "job-1", "state": "completed", "files": 1, "chunks": 4}
        if name == "recall_job_status":
            return {"job_id": "job-1", "state": "unknown"}
        if name == "recall_calibration_status":
            return {"status": "missing", "generation_id": None}
        if name == "recall_tenants":
            return {"tenants": ["default", "acme"]}
        return {}

    def close(self) -> None:
        return None


def test_source_categories_and_physical_tenants(tmp_path: Path) -> None:
    code = tmp_path / "app.py"
    memory = tmp_path / "fact.md"
    code.write_text("print('ok')", encoding="utf-8")
    memory.write_text("a durable fact", encoding="utf-8")

    assert classify(code) is SourceCategory.CODE
    assert classify(memory) is SourceCategory.DOCUMENTS
    assert SourceSelection(SourceCategory.CODE, (code,), "acme").physical_tenant == "acme-code"
    # 🔁 This asserted `user-docs` until 2026-08-19, and the assertion was the bug.
    # The wizard builds THREE corpora per project and memory belongs in the writable, never
    # calibrated one; mapping MEMORY onto `-docs` sent the user's memory into the corpus that is
    # production-routed, strict-trust and calibrated — the wrong destination, and the one place a
    # stray write does the most damage.
    assert (
        SourceSelection(SourceCategory.MEMORY, (memory,), "acme").physical_tenant == "acme-memory"
    )
    # The shared scope comes from the profile now, not a literal "user". A profile naming a
    # different shared scope used to ingest into `user-*` while display and calibration used the
    # configured one, so the two halves silently disagreed about which corpus was being filled.
    shared = SourceSelection(
        SourceCategory.DOCUMENTS, (memory,), "acme", True, shared_profile="everyone"
    )
    assert shared.physical_tenant == "everyone-docs"
    assert classify(tmp_path / "report.pdf") is SourceCategory.DOCUMENTS
    assert classify(tmp_path / "report.docx") is SourceCategory.DOCUMENTS
    assert classify(tmp_path / "metrics.xlsx") is SourceCategory.DOCUMENTS
    assert display_type(tmp_path / "report.pdf", SourceCategory.DOCUMENTS) == "PDF"


def test_collect_files_filters_by_category(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "b.md").write_text("x", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(b"x")

    assert [path.name for path in collect_files([tmp_path], SourceCategory.CODE)] == ["a.py"]
    assert [path.name for path in collect_files([tmp_path], SourceCategory.DOCUMENTS)] == ["b.md", "c.pdf"]


def test_local_scan_prunes_generated_directories_and_limits_claude_files(tmp_path: Path) -> None:
    documents = tmp_path / "Documents"
    claude = tmp_path / ".claude"
    (documents / ".git").mkdir(parents=True)
    (documents / "node_modules").mkdir()
    (documents / "notes.md").write_text("notes", encoding="utf-8")
    (documents / "app.py").write_text("print('ok')", encoding="utf-8")
    (documents / ".git" / "ignored.py").write_text("ignored", encoding="utf-8")
    (documents / "node_modules" / "ignored.js").write_text("ignored", encoding="utf-8")
    (claude / "projects" / "demo" / "memory").mkdir(parents=True)
    (claude / "MEMORY.md").write_text("memory", encoding="utf-8")
    (claude / "projects" / "demo" / "memory" / "notes.md").write_text(
        "memory", encoding="utf-8"
    )
    (claude / "settings.json").write_text("{}", encoding="utf-8")

    assert default_scan_roots(tmp_path) == (documents, claude)
    found = scan_files(default_scan_roots(tmp_path))

    assert [path.relative_to(tmp_path).as_posix() for path in found] == [
        "Documents/app.py",
        "Documents/notes.md",
        ".claude/MEMORY.md",
        ".claude/projects/demo/memory/notes.md",
    ]


def test_vps_runtime_uses_mcp_contract(tmp_path: Path) -> None:
    profile = RuntimeProfile(mode=RuntimeMode.VPS_MCP, endpoint="https://example.test/mcp")
    gateway = FakeGateway()
    runtime = VpsMcpRuntime(profile, gateway)
    runtime.start()

    source = tmp_path / "memo.md"
    source.write_text("memory", encoding="utf-8")
    job = runtime.start_ingest(SourceSelection(SourceCategory.MEMORY, (source,), "default"))

    assert job.job_id == "job-1"
    name, arguments = gateway.calls[-1]
    assert name == "recall_ingest"
    # 🔁 Was `default-docs`. A MEMORY selection must reach the memory corpus; see
    # `test_source_categories_and_physical_tenants` for why the old value was the defect.
    assert arguments["tenant"] == "default-memory"
    assert base64.b64decode(arguments["files"][0]["content_b64"]) == b"memory"
    assert runtime.job_status(job.job_id).state == "completed"


def test_staging_follows_the_configured_index_root_and_never_the_checkout() -> None:
    """`stage_uploads` writes under `RECALL_INDEX_ROOT`, and this suite's root is not the checkout.

    Two claims, deliberately in one test, because either alone is satisfiable by the defect:

    * that the staging root is derived from `RECALL_INDEX_ROOT` at all, the production behaviour
      documented in docs/SECURITY_MODEL.md and NOT changed here;
    * that the value this suite runs with points somewhere disposable. The variable's documented
      default is `.`, the working directory, which for a test session is the repository. Left unset,
      every test that reached `stage_uploads` decoded its upload into `uploads/<tenant>/<job_id>/`
      at the repository root and left it there, untracked, once per run.

    The second assertion is the regression guard for `tests/conftest.py::_confine_index_root`, and
    the reason it lives in a test rather than only in that fixture: an autouse fixture that stops
    doing its job breaks nothing and fails nothing. Delete the `setenv` and this goes red, naming
    the fixture.
    """
    configured = os.environ.get("RECALL_INDEX_ROOT")
    assert configured, (
        "RECALL_INDEX_ROOT is unset, so stage_uploads falls back to the working directory. "
        "tests/conftest.py::_confine_index_root is meant to set it for every test."
    )
    root = Path(configured).resolve()
    checkout = Path(__file__).resolve().parent.parent
    assert root != checkout and checkout not in root.parents, (
        f"RECALL_INDEX_ROOT resolves to {root}, inside the checkout at {checkout}; uploads staged "
        f"during the suite would land in the working tree and show up in `git status`"
    )

    payload = base64.b64encode(b"memory").decode("ascii")
    job_id, staged, total_bytes = stage_uploads("acme", [{"name": "memo.md", "content_b64": payload}])

    assert staged == root / "uploads" / "acme" / job_id
    assert (staged / "memo.md").read_bytes() == b"memory"
    assert total_bytes == len(b"memory")


def test_a_refused_upload_leaves_no_partial_staging_behind() -> None:
    """A rejected batch removes its own staging directory.

    Before this guard, file 1 of a batch whose file 2 had bad base64 stayed on disk under the
    index root, where the next index run over `uploads/` would happily ingest it — content the
    server told the caller it refused.
    """
    root = Path(os.environ["RECALL_INDEX_ROOT"]).resolve()
    good = base64.b64encode(b"kept?").decode("ascii")
    before = set((root / "uploads" / "acme").glob("*")) if (root / "uploads" / "acme").exists() else set()
    with pytest.raises(UploadError):
        stage_uploads(
            "acme",
            [
                {"name": "first.md", "content_b64": good},
                {"name": "second.md", "content_b64": "not-base64!!"},
            ],
        )
    after = set((root / "uploads" / "acme").glob("*")) if (root / "uploads" / "acme").exists() else set()
    assert after == before, "the refused job's staging directory survived the refusal"


def test_duplicate_upload_names_are_refused_not_last_writer_wins() -> None:
    payload = base64.b64encode(b"one").decode("ascii")
    with pytest.raises(UploadError, match="duplicate"):
        stage_uploads(
            "acme",
            [
                {"name": "memo.md", "content_b64": payload},
                {"name": "memo.md", "content_b64": payload},
            ],
        )


@pytest.mark.parametrize("job_key", [None, "sync-memory"])
@pytest.mark.parametrize(
    "names",
    [
        ("Notes/memo.md", "notes/memo.md"),
        ("Notes/Sub/memo.md", "notes/sub/memo.md"),
        ("notes\\memo.md", "NOTES/memo.md"),
    ],
)
def test_upload_refuses_directory_case_aliases_without_changing_staged_content(
    names: tuple[str, str], job_key: str | None
) -> None:
    """STAKES-001: refuse paths that overwrite one document on Windows.

    Red proof: all six parameter nodes failed the refusal assertion on 196f9dbaf,
    with stage_uploads comparing exact relative names. The same test bytes pass
    after its duplicate identity becomes case-insensitive. The refusal must also
    remove disposable staging and preserve any existing stable corpus.
    """
    tenant = "case-aliases"
    tenant_root = Path(os.environ["RECALL_INDEX_ROOT"]) / "uploads" / tenant
    if job_key is not None:
        stage_uploads(
            tenant,
            [{"name": "notes/memo.md", "content_b64": base64.b64encode(b"kept").decode()}],
            job_key=job_key,
        )
    before = {
        path.relative_to(tenant_root): path.read_bytes()
        for path in tenant_root.rglob("*") if path.is_file()
    }
    before_roots = set(tenant_root.glob("*"))
    refusal = None
    try:
        stage_uploads(
            tenant,
            [
                {"name": names[0], "content_b64": base64.b64encode(b"first").decode()},
                {"name": names[1], "content_b64": base64.b64encode(b"second").decode()},
            ],
            job_key=job_key,
        )
    except UploadError as exc:
        refusal = exc
    assert refusal is not None, "case-aliased upload names must be refused on every platform"
    assert "duplicate" in str(refusal)
    assert set(tenant_root.glob("*")) == before_roots
    assert {
        path.relative_to(tenant_root): path.read_bytes()
        for path in tenant_root.rglob("*") if path.is_file()
    } == before


def test_a_nested_upload_name_keeps_its_directories() -> None:
    """A relative path survives staging instead of collapsing to its basename.

    `stage_uploads` used to take `Path(name).name`, which is safe but lossy. Two consequences,
    both of which block any client syncing a real memory directory:

    * `notes/a.md` and `archive/a.md` in one upload both became `a.md`, so the second tripped the
      duplicate-name refusal and the WHOLE upload failed, permanently, for any tree with
      subdirectories;
    * the staged layout stopped matching the caller's, so `Indexer.index_path`'s relative name
      (and therefore `metadata->>'file'`) was a basename rather than a logical path.
    """
    payload = base64.b64encode(b"nested").decode("ascii")
    other = base64.b64encode(b"sibling").decode("ascii")
    _job, staged, total = stage_uploads(
        "acme",
        [
            {"name": "notes/a.md", "content_b64": payload},
            {"name": "archive/a.md", "content_b64": other},
        ],
    )
    assert (staged / "notes" / "a.md").read_bytes() == b"nested"
    assert (staged / "archive" / "a.md").read_bytes() == b"sibling"
    assert total == len(b"nested") + len(b"sibling")


def test_a_backslash_separated_name_is_normalised_not_flattened() -> None:
    """A Windows client sends `notes\\a.md`; it must land at `notes/a.md`, not as one filename.

    Left unhandled, the whole string is a single component on POSIX, so the server would create a
    file literally named `notes\\a.md` and the two sides would disagree about what is stored.
    """
    payload = base64.b64encode(b"win").decode("ascii")
    _job, staged, _total = stage_uploads(
        "acme", [{"name": "notes\\a.md", "content_b64": payload}]
    )
    assert (staged / "notes" / "a.md").read_bytes() == b"win"


def test_the_same_relative_path_twice_is_still_refused() -> None:
    """De-duplication keys on the relative path, which is strictly narrower than the basename."""
    payload = base64.b64encode(b"one").decode("ascii")
    with pytest.raises(UploadError, match="duplicate"):
        stage_uploads(
            "acme",
            [
                {"name": "notes/memo.md", "content_b64": payload},
                {"name": "notes/memo.md", "content_b64": payload},
            ],
        )


@pytest.mark.parametrize(
    "name",
    [
        "../escape.md",
        "notes/../../escape.md",
        "/etc/passwd",
        "C:/Windows/system32/cfg",
        "C:\\Windows\\cfg",
        "\\\\server\\share\\x.md",
        "notes/\x00null.md",
        "a/b/c/d/e/f/g/h/i/too-deep.md",
        "notes/",
        ".",
        "..",
        "",
        # Windows strips trailing dots and spaces, so each of these becomes something other than
        # what it says. `.. ` is a traversal that the exact-`..` check does not see.
        "notes/.. /x.md",
        "a/.../b.md",
        "notes/trailing./x.md",
        "notes/trailing /x.md",
        # Illegal on Windows. Accepting them on Linux would make the two platforms disagree about
        # what a valid upload is, and the Windows failure would be an OSError from write_bytes.
        "notes/a:b.md",
        "notes/a|b.md",
        "notes/a?b.md",
        "notes/a*b.md",
        "notes/a<b>.md",
        'notes/a"b.md',
        "notes/bell\x07.md",
    ],
)
def test_an_unsafe_upload_name_is_refused(name: str) -> None:
    """Accepting directories must not have re-opened traversal.

    The old basename collapse made every one of these harmless by throwing the path away. Keeping
    the path means each has to be refused ON PURPOSE, so this is the guard that replaces the
    accident. Refusal rather than sanitisation: silently rewriting a caller's name stages content
    under a path they neither asked for nor can predict, and the client's manifest would then
    disagree with the server about what is stored.
    """
    payload = base64.b64encode(b"x").decode("ascii")
    with pytest.raises(UploadError):
        stage_uploads("acme", [{"name": name, "content_b64": payload}])


def test_a_refused_nested_upload_leaves_no_directories_behind() -> None:
    """Cleanup removes directories the batch created, not only its files."""
    root = Path(os.environ["RECALL_INDEX_ROOT"]).resolve()
    good = base64.b64encode(b"kept?").decode("ascii")
    tenant_root = root / "uploads" / "acme"
    before = set(tenant_root.glob("*")) if tenant_root.exists() else set()
    with pytest.raises(UploadError):
        stage_uploads(
            "acme",
            [
                {"name": "deep/nest/first.md", "content_b64": good},
                {"name": "deep/nest/second.md", "content_b64": "not-base64!!"},
            ],
        )
    after = set(tenant_root.glob("*")) if tenant_root.exists() else set()
    assert after == before, "the refused job's staging directory survived the refusal"


def test_a_stable_job_key_supersedes_rather_than_accumulating() -> None:
    """The same name uploaded twice lands on one path, so the second content replaces the first.

    This is the fix for the defect measured 2026-09-01: the identical 25-file corpus uploaded
    twice took a tenant from 584 to 1752 chunks. Every upload staged into a fresh `uuid4`
    directory, the manifest keys objects on the staged file's URI, so the same document became two
    objects and BOTH answered — a changed memo never superseded its predecessor. Keying the
    destination on a stable job key is what lets `_carry_forward` see the same URI twice and take
    its re-stamp branch.
    """
    first = base64.b64encode(b"version one").decode("ascii")
    second = base64.b64encode(b"version two").decode("ascii")

    _j1, root1, _t1 = stage_uploads(
        "stable-supersede", [{"name": "notes/memo.md", "content_b64": first}], job_key="sync-memory"
    )
    _j2, root2, _t2 = stage_uploads(
        "stable-supersede", [{"name": "notes/memo.md", "content_b64": second}], job_key="sync-memory"
    )

    assert root1 == root2, "a stable job key must resolve to one destination across calls"
    assert (root2 / "notes" / "memo.md").read_bytes() == b"version two"
    staged = sorted(path.name for path in root2.rglob("*") if path.is_file())
    assert staged == ["memo.md"], f"the superseded copy survived: {staged}"


def test_a_stable_job_key_keeps_the_union_of_uploads() -> None:
    """A file the second upload did not mention is still there, so a client may send only a diff."""
    a = base64.b64encode(b"a").decode("ascii")
    b = base64.b64encode(b"b").decode("ascii")
    _j1, _r1, _t1 = stage_uploads(
        "stable-union", [{"name": "one.md", "content_b64": a}], job_key="sync-memory"
    )
    _j2, root, _t2 = stage_uploads(
        "stable-union", [{"name": "two.md", "content_b64": b}], job_key="sync-memory"
    )
    assert (root / "one.md").read_bytes() == b"a"
    assert (root / "two.md").read_bytes() == b"b"


def test_a_refused_upload_leaves_a_stable_tree_untouched() -> None:
    """Nothing reaches the stable tree unless the whole batch decoded.

    The working directory is fresh on every call precisely so that the refusal path can delete it
    without ever being able to reach a live tree.
    """
    good = base64.b64encode(b"kept").decode("ascii")
    _j, root, _t = stage_uploads(
        "stable-refused", [{"name": "keep.md", "content_b64": good}], job_key="sync-memory"
    )
    before = sorted(path.name for path in root.rglob("*") if path.is_file())
    with pytest.raises(UploadError):
        stage_uploads(
            "stable-refused",
            [
                {"name": "new.md", "content_b64": good},
                {"name": "bad.md", "content_b64": "not-base64!!"},
            ],
            job_key="sync-memory",
        )
    after = sorted(path.name for path in root.rglob("*") if path.is_file())
    assert after == before, f"a refused batch changed the stable tree: {before} -> {after}"


def test_no_working_directory_survives_a_stable_upload() -> None:
    """The spent working directory is removed, or the next manifest names both copies of a file."""
    payload = base64.b64encode(b"x").decode("ascii")
    _j, root, _t = stage_uploads(
        "stable-solo", [{"name": "only.md", "content_b64": payload}], job_key="sync-memory"
    )
    siblings = [path.name for path in root.parent.iterdir() if path.is_dir()]
    assert siblings == ["sync-memory"], f"a working directory was left behind: {siblings}"


@pytest.mark.parametrize("key", ["../escape", "a/b", "/abs", "", "..", "nul"])
def test_an_unsafe_job_key_is_refused(key: str) -> None:
    """A job key names a directory that persists, so it is validated at least as hard as a name."""
    payload = base64.b64encode(b"x").decode("ascii")
    with pytest.raises(UploadError):
        stage_uploads("acme", [{"name": "a.md", "content_b64": payload}], job_key=key)


def test_an_oversized_entry_is_refused_before_it_is_decoded() -> None:
    """The encoded length bounds the decoded size, so the cap fires without materialising it."""
    oversized = "A" * (68 * 1024 * 1024)  # decodes to ~51 MiB, over the 50 MiB cap
    with pytest.raises(UploadError, match="50 MiB"):
        stage_uploads("acme", [{"name": "big.bin", "content_b64": oversized}])


def test_runtime_factory_and_calibration_status() -> None:
    profile = RuntimeProfile(mode=RuntimeMode.VPS_MCP, endpoint="https://example.test/mcp")
    gateway = FakeGateway()
    runtime = create_runtime(profile, gateway)
    runtime.start()
    status = runtime.calibration_status("default-docs")

    assert isinstance(runtime, VpsMcpRuntime)
    assert status.status == "missing"
    assert runtime.list_tenants() == ["default", "acme"]


def test_docker_profile_requires_compose_file() -> None:
    with pytest.raises(ValueError, match="compose file"):
        RuntimeProfile(mode=RuntimeMode.DOCKER)


def test_the_desktop_and_the_wizard_agree_on_corpus_kinds() -> None:
    """The desktop's category-to-kind map must cover exactly the wizard's `CorpusKind`.

    These are two halves of one agreement written in two packages. The half that was wrong sent
    MEMORY to `-docs`, and nothing failed because nothing compared them. Pinned here so a fourth
    kind cannot be added on one side alone.
    """
    from typing import get_args

    from recall.desktop.models import _KIND_BY_CATEGORY
    from recall.wizard.corpora import CorpusKind

    assert set(_KIND_BY_CATEGORY.values()) == set(get_args(CorpusKind))
    assert set(_KIND_BY_CATEGORY) == set(SourceCategory), "every category must map to a corpus"


def test_the_shared_scope_is_offered_only_when_it_can_be_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """"All projects (shared memory)" pointed at a tenant no wizard install provisions.

    The wizard builds `<project>-docs/code/memory` and never a `user-*` scope, so this permanent
    menu entry resolved to a service that does not exist and refused whenever anyone chose it. The
    legacy `docker-compose.desktop.yml` DOES define `recall-user-docs`, which is why the entry
    looked fine there and only broke on the installs the wizard produces.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    class UiRuntime:
        def __init__(self, servable: set[str]) -> None:
            self._servable = servable

        def start(self) -> None: ...
        def stop(self) -> None: ...
        def health(self) -> dict[str, str]:
            return {"status": "ready"}
        def list_tenants(self) -> list[str]:
            return ["default"]

        def _service_for_tenant(self, scope: str) -> str:
            if scope not in self._servable:
                raise RuntimeErrorBase(f"no service for {scope}")
            return f"recall-{scope}"

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    app = QApplication.instance() or QApplication([])

    wizard_stack = MainWindow(profile, runtime=UiRuntime({"default-docs", "default-memory"}))
    try:
        labels = [wizard_stack.scope.itemText(i) for i in range(wizard_stack.scope.count())]
        assert "All projects (shared memory)" not in labels, (
            "a scope the stack cannot serve must not be offered"
        )
    finally:
        wizard_stack.close()
        app.processEvents()

    legacy = MainWindow(profile, runtime=UiRuntime({"default-docs", "user-docs", "user-code"}))
    try:
        labels = [legacy.scope.itemText(i) for i in range(legacy.scope.count())]
        assert "All projects (shared memory)" in labels, "a legacy install must keep the entry"
    finally:
        legacy.close()
        app.processEvents()


def test_the_calibration_page_reports_on_the_corpus_it_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Memory row used to display the DOCS tenant's calibration.

    `("Memory", "docs")` meant two rows read the same corpus under different names, so the Memory
    row showed a certification belonging to something else — and it read as reassuring, because the
    docs corpus is the one that certifies. The memory corpus is deliberately never calibrated, so
    "missing" is its honest status.

    ⚠️ This test exists because a mutation run caught the gap: reverting the Memory row and
    reverting the shared-scope guard both stayed GREEN across the whole suite, since nothing
    exercised `_calibration_targets` at all.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    class UiRuntime:
        def __init__(self, servable: set[str]) -> None:
            self._servable = servable

        def start(self) -> None: ...
        def stop(self) -> None: ...
        def health(self) -> dict[str, str]:
            return {"status": "ready"}
        def list_tenants(self) -> list[str]:
            return ["default"]

        def _service_for_tenant(self, scope: str) -> str:
            if scope not in self._servable:
                raise RuntimeErrorBase(f"no service for {scope}")
            return f"recall-{scope}"

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    app = QApplication.instance() or QApplication([])

    window = MainWindow(profile, runtime=UiRuntime({"default-docs", "default-memory"}))
    try:
        targets = window._calibration_targets()
        by_corpus = {corpus: tenant for _label, corpus, tenant in targets}

        assert by_corpus["Memory"] == "default-memory", "the Memory row must read the memory corpus"
        assert by_corpus["Documents"] == "default-docs"
        assert by_corpus["Code"] == "default-code"
        assert len({t for _l, _c, t in targets}) == len(targets), (
            "each row must name a distinct tenant; two rows on one corpus is how the Memory row "
            "came to report another corpus's certification"
        )
        assert not any(label == "All projects" for label, _c, _t in targets), (
            "a scope the stack cannot serve must not get calibration rows either"
        )
    finally:
        window.close()
        app.processEvents()


def test_dsn_visibility_masks_the_saved_value(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLineEdit

    from recall.desktop.ui import MainWindow

    dsn = "postgresql://example:fixture@localhost/example"
    app = QApplication.instance() or QApplication([])
    profile = RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn=dsn)
    window = MainWindow(profile, runtime=SimpleNamespace(stop=lambda: None))
    try:
        assert window.dsn_edit.echoMode() == QLineEdit.EchoMode.Password
        assert window.dsn_edit.text() == dsn
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_calibration_refresh_coalesces_and_blocks_actions(
    monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    from types import SimpleNamespace

    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from recall.desktop.ui import MainWindow

    app = QApplication.instance() or QApplication([])
    profile = RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://example@localhost/example")
    window = MainWindow(profile, runtime=SimpleNamespace(stop=lambda: None))
    workers = []
    dialogs = []
    monkeypatch.setattr(window, "_run", lambda *worker: workers.append(worker))
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *args: dialogs.append(args) or QMessageBox.StandardButton.No,
    )
    try:
        window._refresh_calibration_table()
        tenant = window._calibration_targets_by_row[0][2]
        window._calibration_results[tenant] = SimpleNamespace(calibration_id="fixture")
        window._run_selected_calibration()
        window._publish_calibration_row(0)
        assert dialogs == []

        window._refresh_calibration_table()
        assert len(workers) == 1
        _, success, failure = workers[0]
        if outcome == "success":
            success([])
        else:
            failure("fixture error")
        assert window.calibration_table.isEnabled()
        window._refresh_calibration_table()
        assert len(workers) == 2
    finally:
        window.close()
        app.processEvents()


def test_calibration_refresh_reads_a_changed_roster_after_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    app = QApplication.instance() or QApplication([])
    profile = RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://example@localhost/example")
    window = MainWindow(profile, runtime=SimpleNamespace(stop=lambda: None))
    workers = []
    targets = [("Default", "Documents", "default-docs")]
    monkeypatch.setattr(window, "_run", lambda *worker: workers.append(worker))
    monkeypatch.setattr(window, "_calibration_targets", lambda: list(targets))
    try:
        window._refresh_calibration_table()
        targets.append(("Second", "Documents", "second-docs"))
        window._refresh_calibration_table()
        assert len(workers) == 1
        workers[0][1]([])
        assert len(workers) == 2
        assert window._calibration_targets_by_row == targets
    finally:
        window.close()
        app.processEvents()


def test_every_background_job_delivers_its_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_run`'s callbacks were arriving by luck, and every page depends on them.

    ⚠️ `_Worker` is a `QRunnable` with `autoDelete` on, so the instant `run()` returns Qt destroys
    it, taking `_WorkerSignals` with it and purging the queued cross-thread call. Measured on
    PySide6 6.11 with five identical jobs: **1 of 5 arrived**; the anti-regression reviewer measured
    **0 of 5** on the same code. It is a garbage-collection race, not a deterministic failure, which
    is why it survived: it works often enough to look correct.

    This is not specific to provisioning. Connect, ingest, calibration and the GitHub download all
    go through `_run`, so all of them could silently never report. Ten jobs rather than one, because
    a race that fires nine times out of ten is exactly what a single-job test would bless.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    class UiRuntime:
        def start(self) -> None: ...
        def stop(self) -> None: ...
        def health(self) -> dict[str, str]:
            return {"status": "ready"}
        def list_tenants(self) -> list[str]:
            return ["default"]

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(profile, runtime=UiRuntime())
    try:
        # ⚠️ **The structural assertion comes first, and it is the one that pins the fix.** The
        # defect is a garbage-collection RACE, so a timing test blesses the broken code whenever
        # the collector is slow: mutating the fix away and running the delivery check below passed.
        # These two properties are what stop the runnable being destroyed before Qt delivers its
        # queued signal, and they hold deterministically.
        held: list[object] = []
        window.pool.start = lambda worker: held.append(worker)  # type: ignore[method-assign]  # a recording stub in place of the method for this test
        window._run(lambda: 1, lambda _value: None)
        assert held, "the job must reach the pool"
        assert held[0].autoDelete() is False, (
            "a QRunnable with autoDelete on is destroyed the moment run() returns, taking its "
            "signals object with it and purging the queued callback"
        )
        # Membership, not equality: the window dispatches its own connect job during construction,
        # so the list is not empty when this test starts.
        assert held[0] in window._workers, "`_run` must keep a reference to the live worker"
        window._workers.clear()
        del window.pool.start

        delivered: list[object] = []
        jobs = 10
        for index in range(jobs):
            window._run(lambda i=index: i, lambda value: delivered.append(value))

        # Waits for the release too, not just the callback. Each connection to a cross-thread
        # signal is its own queued call, so the last `append` can arrive while its matching
        # `_release` is still queued behind it — exiting on the callback alone made this test
        # flaky against correct code.
        deadline = time.time() + 10.0
        while time.time() < deadline and (len(delivered) < jobs or window._workers):
            app.processEvents()
            time.sleep(0.02)

        assert len(delivered) == jobs, (
            f"only {len(delivered)} of {jobs} background jobs reported. `_run` must keep a "
            f"reference to its worker; without one the runnable is deleted before Qt delivers "
            f"the queued signal, and every page that loads data in the background can hang."
        )
        assert window._workers == [], "a finished job must release its worker"
    finally:
        window.close()
        app.processEvents()


def test_a_project_that_was_created_but_would_not_start_is_reported_as_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Creating and starting are two outcomes, and the third state has to survive.

    ⚠️ Moving provisioning onto the worker pool collapsed them: any failure became "Cannot create
    {name}" and dropped the name from the selector. By then `add_project` has already written the
    compose file and the tenants exist, so that message asserts a state the code did create — and
    a retry then finds nothing to add, reports "already exists", and never starts anything, leaving
    the user with no route back to a running stack. Caught by the anti-regression review, not by a
    test, which is why this one exists.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    class UiRuntime:
        def start(self) -> None:
            raise RuntimeErrorBase("dependency failed to start: container is unhealthy")

        def stop(self) -> None: ...
        def health(self) -> dict[str, str]:
            return {"status": "ready"}
        def list_tenants(self) -> list[str]:
            return ["default"]
        def _service_for_tenant(self, scope: str) -> str:
            return f"recall-{scope}"

    class _Added:
        tenants = ("acme-docs", "acme-code", "acme-memory")
        compose_path = Path("docker-compose.recall.yml")

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(profile, runtime=UiRuntime())
    try:
        window._project_names.append("acme")

        # ⚠️ Drive `_do_provision`, NOT `_provision_done`. The first version of this test called
        # the display handler with a hand-built tuple, so it exercised the wording and nothing
        # about the routing: deleting the try/except in `_do_provision` left the whole suite green.
        # The reviewer proved that by mutation. The routing is the finding, so the routing is what
        # this asserts.
        monkeypatch.setattr(
            "recall.wizard.projects.add_project", lambda *a, **k: _Added(), raising=False
        )
        added, start_error = window._do_provision("acme", "docker-compose.desktop.yml")

        assert start_error, "a failing start must be RETURNED, not raised into _provision_failed"
        assert added is not None, "the project object must survive a start failure"

        window._provision_done("acme", (added, start_error))
        text = window.status.text()

        assert "exists" in text.lower(), f"a written project must not be reported as absent: {text}"
        assert "cannot create" not in text.lower(), (
            "the compose file was already written, so 'cannot create' is a false claim"
        )
        assert "acme" in window._project_names, "a created project must stay in the selector"
        assert window.scope.isEnabled(), "every outcome must re-enable the scope selector"
    finally:
        window.close()
        app.processEvents()


def test_provisioning_is_dispatched_to_the_pool_not_the_gui_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-inlining the provision would restore the frozen window with a fully green suite.

    `_provision_project` used to call `add_project` and `runtime.start()` directly inside a
    `currentIndexChanged` slot, so the window stopped repainting and Windows marked it
    "(Not Responding)" for the length of a compose `up --wait` — which on a first start includes
    building the image. Four auditors reported it. The sibling test drives `_do_provision`
    directly, so it says nothing about HOW `_do_provision` is reached; this asserts the dispatch.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    def _never(*args: object, **kwargs: object) -> object:
        raise AssertionError("add_project ran on the GUI thread; it must go through the pool")

    monkeypatch.setattr("recall.wizard.projects.add_project", _never, raising=False)

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(profile, runtime=DockerRuntime(profile))
    try:
        dispatched: list[tuple[object, ...]] = []
        window._run = lambda fn, done, failed=None: dispatched.append((fn, done, failed))  # type: ignore[method-assign]  # a recording stub in place of the method for this test

        window._provision_project("acme")

        assert dispatched, "provisioning must be handed to the worker pool, not run inline"
        assert all(callable(part) for part in dispatched[0]), "fn, done and failed are all callables"
        assert window.scope.isEnabled() is False, (
            "the scope selector must be disabled while the job is outstanding"
        )
    finally:
        window.close()
        app.processEvents()


def test_a_retry_starts_the_stack_even_when_nothing_new_was_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stranding case: a retry after a failed start finds nothing to add.

    ⚠️ The old code returned before starting when `created_anything` was False, so a user whose
    first attempt created the project but failed to start it was told "already exists" forever,
    with the services still down and no route back. `start()` is therefore called unconditionally.
    The sibling test's fixture has three tenants, so it cannot see this: reintroducing the guard
    would leave it green.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    class _AlreadyThere:
        tenants: tuple[str, ...] = ()
        already_present = ("acme-docs", "acme-code", "acme-memory")
        compose_path = Path("docker-compose.recall.yml")

    starts: list[int] = []

    class UiRuntime:
        def start(self) -> None:
            starts.append(1)

        def stop(self) -> None: ...
        def health(self) -> dict[str, str]:
            return {"status": "ready"}
        def list_tenants(self) -> list[str]:
            return ["default"]

    monkeypatch.setattr(
        "recall.wizard.projects.add_project", lambda *a, **k: _AlreadyThere(), raising=False
    )

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(profile, runtime=UiRuntime())
    try:
        # DRAIN the window's own connect job first. It calls `start()` on a worker thread and can
        # land at any moment, so neither an absolute count nor a delta measured around the call is
        # stable — both were flaky before this loop.
        import time as _time

        deadline = _time.time() + 10.0
        while _time.time() < deadline and window._workers:
            app.processEvents()
            _time.sleep(0.02)
        app.processEvents()

        before = len(starts)
        added, start_error = window._do_provision("acme", "docker-compose.recall.yml")

        assert len(starts) - before == 1, (
            "a retry must still start the stack; skipping it when nothing was created is what "
            "left the user with a created project and no way to run it"
        )
        assert not start_error
        window._provision_done("acme", (added, start_error))
        assert "already exists" in window.status.text().lower()
    finally:
        window.close()
        app.processEvents()


def test_a_compose_failure_reports_dockers_own_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """A build failure, a pull denial and an unhealthy dependency were one identical sentence.

    `str(CalledProcessError)` is only "Command '[...]' returned non-zero exit status 1", and the
    stderr had already been captured and thrown away — on exactly the paths that now build images
    and provision projects. `stack.bring_up` already extracted it; this copies that.
    """
    import subprocess as _subprocess

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="whatever.yml")
    runtime = DockerRuntime(profile)

    def failing(command, **kwargs):  # noqa: ANN001, ANN003  # a fake subprocess.run that takes whatever the caller passes
        raise _subprocess.CalledProcessError(
            1, command, output="", stderr="dependency failed to start: container is unhealthy"
        )

    monkeypatch.setattr(_subprocess, "run", failing)
    with pytest.raises(RuntimeErrorBase) as failure:
        runtime._compose("up", "-d", "--wait")
    assert "container is unhealthy" in str(failure.value), (
        "the captured stderr must reach the user; without it every compose failure reads alike"
    )

    def timing_out(command, **kwargs):  # noqa: ANN001, ANN003  # a fake subprocess.run that takes whatever the caller passes
        raise _subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(_subprocess, "run", timing_out)
    with pytest.raises(RuntimeErrorBase) as timeout:
        runtime._compose("up", "-d", "--wait")
    text = str(timeout.value)
    assert "did not finish" in text and "1800" in text, (
        "a timeout must say so, and name the budget, rather than reading as a failure"
    )


def test_an_invalid_profile_does_not_stop_the_app_opening(tmp_path: Path) -> None:
    """A file that PARSES but does not validate must fall back, not raise.

    ⚠️ `load_profile` caught `(OSError, ValueError)` around `json.loads` and then constructed the
    `RuntimeProfile` OUTSIDE the guard — and `from_dict` raises `ValueError` too: an unknown
    `RuntimeMode`, a docker profile with no compose file, an empty `default_tenant`. So an invalid
    profile escaped through the unguarded call in `main.py` and the application would not open,
    which a bad settings file must never cause.
    """
    import json as _json

    bad = tmp_path / "runtime.json"

    bad.write_text(_json.dumps({"mode": "docker"}), encoding="utf-8")  # no compose_file
    assert profiles.load_profile(bad) is None, "a docker profile with no compose file must not raise"

    bad.write_text(_json.dumps({"mode": "not-a-mode"}), encoding="utf-8")
    assert profiles.load_profile(bad) is None, "an unknown runtime mode must not raise"

    bad.write_text("not json at all", encoding="utf-8")
    assert profiles.load_profile(bad) is None

    good = tmp_path / "good.json"
    good.write_text(
        _json.dumps({"mode": "docker", "compose_file": "docker-compose.desktop.yml"}),
        encoding="utf-8",
    )
    assert profiles.load_profile(good) is not None, "a valid profile must still load"


def test_a_project_name_drops_every_corpus_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    """`-memory` was missing, which is the same omission `runtime.py` records making three times.

    A runtime that returns raw tenant names — the base `RuntimeManager.list_tenants` does, reading
    `recall_tenants` — then yields a phantom project called `<project>-memory`, and the calibration
    page builds `<project>-memory-docs` from it.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from recall.desktop.ui import _project_name

    assert _project_name("acme-docs") == "acme"
    assert _project_name("acme-code") == "acme"
    assert _project_name("acme-memory") == "acme", "the memory suffix must be dropped too"
    assert _project_name("acme") == "acme"


def test_a_build_gets_a_longer_budget_than_a_status_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One 120s timeout governed every compose verb, and it could not cover the work.

    The generated stack gives each tenant service a `build:` stanza and nothing in the install path
    ever builds it, so the desktop's first `up` builds LibreOffice plus a PyPI install. Separately
    the database healthcheck carries `start_period: 180s`, already longer than the old cap, so
    `up --wait` was killed while Compose was still legitimately waiting. Five auditors reached this
    from five directions.
    """
    import subprocess as _subprocess

    from recall.desktop.runtime import _QUICK_VERB_TIMEOUT, _SLOW_VERB_TIMEOUT

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="whatever.yml")
    runtime = DockerRuntime(profile)
    seen: dict[str, int] = {}

    def fake_run(command, **kwargs):  # noqa: ANN001, ANN003  # a fake subprocess.run that takes whatever the caller passes
        seen[command[command.index("whatever.yml") + 1]] = kwargs["timeout"]
        return _subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(_subprocess, "run", fake_run)

    runtime._compose("up", "-d", "--wait")
    runtime._compose("config", "--services")

    assert seen["up"] == _SLOW_VERB_TIMEOUT
    assert seen["config"] == _QUICK_VERB_TIMEOUT
    assert seen["up"] > 240, (
        "an `up` must outlast the healthcheck it waits on: start_period 180s plus "
        "interval 2s x retries 30"
    )


def test_the_corpus_suffixes_match_the_wizards_kinds() -> None:
    """The desktop's scope suffixes must equal the wizard's `CorpusKind`, or services go missing.

    Pinned rather than imported: `recall.desktop` keeps no import dependency on `recall.wizard`,
    but a divergence between them is exactly the bug this branch exists to remove, so it fails a
    test instead of waiting to be noticed. The first version of the topology change spelled
    `("-docs", "-code")` inline in three places and omitted `-memory`, which every install builds,
    so `recall-<project>-memory` was excluded from the schema loop and from the project list.
    """
    from typing import get_args

    from recall.desktop.runtime import _CORPUS_SUFFIXES
    from recall.wizard.corpora import CorpusKind

    assert set(_CORPUS_SUFFIXES) == {f"-{kind}" for kind in get_args(CorpusKind)}


def test_docker_runtime_reads_its_topology_from_the_compose_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The UI could not drive the stack the wizard installs, and this is why.

    `_service_for_tenant` was a literal four-entry dict mapping `default-docs` to `recall-docs`.
    The wizard names every service `recall-<tenant>`, so it writes `recall-default-docs`. Measured
    against a generated compose document, EVERY scope missed, the default one included, so the
    mismatch was never confined to projects the user had added.

    Three claims from one fake service list, because any one alone is satisfiable by the defect:
    the wizard's naming must resolve, an unknown scope must be refused with what IS on offer, and
    `list_tenants` must report what the file contains rather than a constant. The legacy names are
    covered by `test_docker_runtime_still_serves_the_pre_wizard_compose_file`, which needs a
    different fixture — this one contains no legacy name, so it cannot assert anything about them.
    """
    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="whatever.yml")
    runtime = DockerRuntime(profile)
    monkeypatch.setattr(
        runtime,
        "_service_names",
        lambda: frozenset({"db", "recall-default-docs", "recall-default-code", "recall-acme-docs"}),
    )

    assert runtime._service_for_tenant("default-docs") == "recall-default-docs"
    assert runtime._service_for_tenant("acme-docs") == "recall-acme-docs"
    assert runtime.list_tenants() == ["acme", "default"]

    with pytest.raises(RuntimeErrorBase) as refusal:
        runtime._service_for_tenant("nothere-docs")
    # Scopes, not service names: the refusal answers in the vocabulary of the argument it refused,
    # and it is built from the same predicate the rest of the class uses, so it can never advertise
    # a sidecar the compose file happens to carry as something this call accepts.
    assert "acme-docs" in str(refusal.value), "a refusal must say what IS on offer"
    assert "recall-acme-docs" not in str(refusal.value), "and say it as a scope, not a service"
    assert "wizard" in str(refusal.value), "and what would make the scope servable"


@pytest.mark.parametrize("serving_lineage", [None, "match", "LINEAGE_MISMATCH"])
def test_docker_start_applies_the_schema_only_where_a_tenant_lives(
    monkeypatch: pytest.MonkeyPatch,
    serving_lineage: str | None,
) -> None:
    """`start()` must not run `recall schema apply` inside every non-database service.

    The first version of this loop was `services - {"db"}`, which would reach any sidecar the
    compose file happens to carry. `_compose` runs with check=True, so one unrelated service would
    fail the whole start, and the stack would look broken because of a container nothing needed.
    """
    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="whatever.yml")
    gateway = FakeGateway()
    fake_call = gateway.call

    def fake_stats(name: str, arguments: dict) -> dict:
        result = fake_call(name, arguments)
        if serving_lineage is not None:
            result["serving_lineage"] = serving_lineage
        return result

    monkeypatch.setattr(gateway, "call", fake_stats)
    runtime = DockerRuntime(profile, gateway)
    calls: list[tuple[str, ...]] = []

    def fake_compose(*args: str) -> CompletedProcess[str]:
        calls.append(args)
        return CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(runtime, "_compose", fake_compose)
    monkeypatch.setattr(
        runtime,
        "_service_names",
        lambda: frozenset(
            {"db", "recall-default-docs", "recall-default-code", "recall-default-memory",
             "otel-collector", "recall-backup"}
        ),
    )
    if serving_lineage == "LINEAGE_MISMATCH":
        with pytest.raises(RuntimeErrorBase, match="LINEAGE_MISMATCH for default-docs"):
            runtime.start()
        assert runtime.health()["status"] == "failed"
    else:
        runtime.start()
        assert runtime.health()["status"] == "ready"
    assert runtime.health()["serving_lineage"] == (serving_lineage or "unverified")
    assert gateway.calls == [("recall_stats", {})]

    applied = [args[2] for args in calls if "schema" in args]
    # ONCE, not once per service. `schema apply` migrates a database and every service in the stack
    # shares one migration DSN, so the second and later applies were identical redundant work that
    # made startup scale with the number of projects: roughly 3-6s per service, sequentially.
    assert len(applied) == 1, f"schema apply ran {len(applied)} times: {applied}"
    # And in a service that actually serves a tenant. `services - {"db"}` would have reached the
    # sidecars, and `_compose` runs with check=True, so one unrelated service fails the whole start.
    assert applied[0].startswith("recall-default-"), f"schema apply reached {applied}"


def test_restarting_the_stack_forgets_the_routing_it_derived(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cached gateway must not outlive the topology it was resolved from.

    `_gateways` memoises a fully resolved `docker compose exec <service> ...` argv, not a lookup.
    Clearing only `_services` left the two disagreeing: re-run the wizard while the window is open,
    press Reconnect, and the refreshed topology would be correct while every already-connected
    tenant kept writing to the service resolved before. Since the chosen service IS the corpus on
    this path, that is a silent misroute of ingest, not merely a stale name.

    Asserted through `_compose` rather than through `start()`, because `apply_update()` restarts
    the stack too and was missed the first time; the invalidation belongs to the mutating verb.
    """
    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="whatever.yml")
    runtime = DockerRuntime(profile)
    monkeypatch.setattr(runtime, "_service_names", lambda: frozenset({"db", "recall-a-docs"}))
    monkeypatch.setattr("subprocess.run", lambda *a, **k: None)

    closed: list[str] = []

    class Gateway:
        def close(self) -> None:
            closed.append("closed")

    runtime._services = frozenset({"db", "recall-a-docs"})
    runtime._gateways["a-docs"] = Gateway()  # type: ignore[assignment]  # a test double in place of the real gateway

    runtime._compose("up", "-d", "--wait")

    assert runtime._services is None, "the topology cache must be dropped"
    assert runtime._gateways == {}, "and so must the routing derived from it"
    assert closed == ["closed"], "a dropped gateway must be closed, not leaked"


def test_the_pinned_restart_does_not_pull_a_newer_build_of_a_moving_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invariant: "Restart stack (pinned images)" restarts on the images already on disk.

    Failure mode: it ran `docker compose pull` first, so on the wizard's stack, whose database is
    the moving tag `pgvector/pgvector:pg18`, it fetched a newer build and `up` recreated the
    database on it (CCA run 20261119T212834Z, DEPLOY-003).

    Red proof: against master f25e5ab1e (`DockerRuntime.restart_with_pinned_images` calling
    `self._compose("pull")`) this failed on the equality below; recorded in the PR.
    """
    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="whatever.yml")
    runtime = DockerRuntime(profile)
    verbs: list[tuple[str, ...]] = []
    monkeypatch.setattr(runtime, "_compose", lambda *args: verbs.append(args))
    calls = []
    monkeypatch.setattr(runtime, "_call_for", lambda *args: calls.append(args) or {"serving_lineage": "match"})
    monkeypatch.setattr(runtime, "health", lambda: {"ok": True})

    runtime.restart_with_pinned_images()

    assert verbs == [("restart",), ("up", "-d", "--wait", "--no-recreate")]
    assert calls == [("default-docs", "recall_stats", {})]


def test_docker_start_refuses_a_stack_with_no_tenant_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Applying no migrations at all must fail loudly, not report ready.

    The hardcoded loop this replaced failed here by accident: `check=True` hit a missing service.
    A derived loop instead matches nothing, applies nothing, and falls through to `health()`, so a
    stack that can serve nothing would have looked like a clean start.
    """
    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="whatever.yml")
    runtime = DockerRuntime(profile)
    monkeypatch.setattr(runtime, "_compose", lambda *args: None)
    monkeypatch.setattr(runtime, "_service_names", lambda: frozenset({"db", "otel-collector"}))
    monkeypatch.setattr(runtime, "health", lambda: {"status": "ready"})

    with pytest.raises(RuntimeErrorBase, match="no tenant-serving MCP service"):
        runtime.start()


def test_docker_runtime_still_serves_the_pre_wizard_compose_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`docker-compose.desktop.yml` shipped before the wizard and names services differently.

    An existing install must keep working, so the legacy names resolve too. `recall-docs` must map
    back to the `default` project and not invent one called `docs`, which a naive prefix strip does.
    """
    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    runtime = DockerRuntime(profile)
    monkeypatch.setattr(
        runtime,
        "_service_names",
        lambda: frozenset(
            {"db", "recall-docs", "recall-code", "recall-user-docs", "recall-user-code"}
        ),
    )

    assert runtime._service_for_tenant("default-docs") == "recall-docs"
    assert runtime._service_for_tenant("user-code") == "recall-user-code"
    assert runtime.list_tenants() == ["default"]


def test_updates_never_downgrade() -> None:
    assert is_newer("0.9.4", "0.9.5")
    assert not is_newer("0.9.5", "0.9.4")


def test_page_watermarks_scope_transparent_group_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QGroupBox, QLabel

    from recall.desktop.ui import MainWindow

    app = QApplication.instance() or QApplication([])

    class UiRuntime:
        def start(self) -> None:
            return None

        def health(self) -> dict[str, str]:
            return {"status": "ready"}

        def list_tenants(self) -> list[str]:
            return ["default"]

        def stop(self) -> None:
            return None

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    window = MainWindow(profile, runtime=UiRuntime())

    assert window.settings_page.findChildren(QGroupBox, "watermarkGroup")
    assert window.github_page.findChildren(QGroupBox, "watermarkGroup") == []
    assert "QGroupBox#watermarkGroup" in window.styleSheet()
    window.resize(980, 760)
    window.show()
    app.processEvents()
    assert window.scan_button.isVisible()
    assert window.scan_button.text() == "Scan"
    assert window.scan_button.parentWidget().objectName() == "queueActions"
    format_hint = window.queue_page.findChild(QLabel, "dropHint")
    assert format_hint is not None
    assert format_hint.text().count("\n") == 1
    assert not format_hint.wordWrap()
    assert window.github_download_button.text() == "DOWNLOAD"
    assert window.github_download_button.objectName() == "downloadButton"
    assert window.github_download_button.size().toTuple() == window.main_button.size().toTuple()
    assert window.github_clear_button.size().toTuple() == window.github_download_button.size().toTuple()
    assert "rgba(215, 165, 42, 0.22)" in window.styleSheet()
    assert "QTableWidget#calibrationTable { selection-background-color: transparent; }" in window.styleSheet()
    assert "QWidget#calibrationActionsCell { background: transparent; }" in window.styleSheet()
    assert window.calibration_table.itemDelegate()._hide_selection is True

    window.close()
    app.processEvents()


def test_closing_the_window_never_waits_on_a_long_running_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """⛔ `waitForDone()` with no argument waits FOREVER, and the window used to call it that way.

    A provisioning worker sits inside `docker compose up`, whose timeout is 1800 seconds. So
    closing the window during a first install froze the entire application for up to half an hour,
    unresponsive and silent — the state Windows offers to kill for you, and killing it mid-provision
    is how a stack ends up half-created.

    It surfaced as FLAKINESS rather than a failure:
    `test_provisioning_is_dispatched_to_the_pool_not_the_gui_thread` hung only when Docker was busy
    enough to make the wait exceed the test timeout. It passed on a quiet machine and hung on a
    loaded one, which is why it survived several green full-suite runs.

    Asserted two ways, because either alone is weak. The elapsed bound is the property that matters
    but is a timing assertion; the structural check is that a bound was passed AT ALL, which is what
    actually regressed and cannot pass by luck.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(profile, runtime=DockerRuntime(profile))

    waits: list[object] = []
    real_wait = window.pool.waitForDone

    def _record(*args: object) -> bool:
        waits.append(args[0] if args else None)
        return bool(real_wait(*args))

    monkeypatch.setattr(window.pool, "waitForDone", _record)

    release = threading.Event()
    started = threading.Event()

    def _long_job() -> str:
        started.set()
        # Stands in for `docker compose up`. Released in `finally` so a failing assertion cannot
        # leave a thread parked in the pool for the rest of the session.
        release.wait(timeout=60)
        return "done"

    try:
        window._run(_long_job, lambda _result: None)
        assert started.wait(timeout=10), "the worker never started, so this proves nothing"

        began = time.monotonic()
        window.close()
        elapsed = time.monotonic() - began

        assert waits, "closeEvent must call waitForDone"
        assert waits[0] is not None, (
            "waitForDone was called with NO argument, which waits forever; that is the defect"
        )
        assert isinstance(waits[0], int) and 0 < waits[0] <= 10_000, (
            f"the close wait must be bounded and short, got {waits[0]!r}"
        )
        assert elapsed < 30, (
            f"closing took {elapsed:.1f}s with a job still running; it must not wait for the job"
        )
    finally:
        release.set()
        window.pool.waitForDone(30_000)
        app.processEvents()


# ----------------------------------------------------------------------------------------------
# The third runtime: a PostgreSQL the user already runs, with no container anywhere
# ----------------------------------------------------------------------------------------------


def test_a_local_database_profile_needs_a_dsn() -> None:
    """Each mode's required field is checked at construction, where the answer is still cheap."""
    with pytest.raises(ValueError, match="dsn"):
        RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE)

    profile = RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@127.0.0.1:5432/r")
    assert profile.dsn == "postgresql://u:p@127.0.0.1:5432/r"


def test_the_dsn_survives_a_profile_round_trip(tmp_path: Path) -> None:
    """A field that saves but does not load is a setting the user re-enters every launch."""
    original = RuntimeProfile(
        mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@127.0.0.1:5432/r"
    )

    restored = RuntimeProfile.from_dict(original.to_dict())

    assert restored == original


def test_each_mode_selects_its_own_runtime() -> None:
    """⚠️ Compared against the ENUM, not the string it used to compare against.

    The old form fell through to `DockerRuntime` for anything it did not recognise, so a mode added
    to `RuntimeMode` and forgotten here became a Docker runtime with no compose file — a confusing
    failure some distance from its cause.
    """
    from recall.desktop.runtime import LocalDatabaseRuntime, VpsMcpRuntime, create_runtime

    docker = create_runtime(
        RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    )
    vps = create_runtime(
        RuntimeProfile(mode=RuntimeMode.VPS_MCP, endpoint="https://example.test/mcp")
    )
    local = create_runtime(
        RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@127.0.0.1:5432/r")
    )

    assert isinstance(docker, DockerRuntime)
    assert isinstance(vps, VpsMcpRuntime)
    assert isinstance(local, LocalDatabaseRuntime)

    modes = {mode for mode in RuntimeMode}
    covered = {RuntimeMode.DOCKER, RuntimeMode.VPS_MCP, RuntimeMode.LOCAL_DATABASE}
    assert modes == covered, (
        f"RuntimeMode gained {modes - covered} and this test did not notice; create_runtime "
        "silently falls back to Docker for anything it does not name"
    )


def test_every_tenant_gets_its_own_server_with_its_own_tenant_variable() -> None:
    """⛔ One shared server would answer every scope from whichever tenant started it.

    Not an error. A confident, well-formed answer about the wrong corpus, which is the failure this
    project treats as the worst available. `RECALL_TENANT` is per-process, so the separation has to
    be one process per tenant.
    """
    from recall.desktop.runtime import LocalDatabaseRuntime

    dsn = "postgresql://u:p@127.0.0.1:5432/r"
    runtime = LocalDatabaseRuntime(RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn=dsn))

    docs = runtime._gateway_for("myproject-docs")
    code = runtime._gateway_for("myproject-code")

    assert docs is not code, "two scopes must not share one server"
    assert docs is runtime._gateway_for("myproject-docs"), "and the same scope must be cached"
    common = {"RECALL_SERVING_DSN": dsn, "RECALL_DSN": dsn, "RECALL_TRANSPORT": "stdio"}
    assert docs.env == {**common, "RECALL_TENANT": "myproject-docs"}
    assert code.env == {**common, "RECALL_TENANT": "myproject-code"}


def test_the_server_is_launched_with_an_absolute_interpreter() -> None:
    """A bare `python` resolves against whatever PATH the desktop inherited.

    On Windows that is routinely the Microsoft Store stub, which opens the Store rather than
    running anything, and the user sees a server that will not start with no cause named. Same
    reasoning, and the same fix, as the server blocks the wizard writes for Claude Code.
    """
    import sys

    from recall.desktop.runtime import LocalDatabaseRuntime

    runtime = LocalDatabaseRuntime(
        RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@127.0.0.1:5432/r")
    )

    command = runtime._gateway_for("default").command

    assert command is not None
    assert command[0] == sys.executable
    assert Path(command[0]).is_absolute()
    assert command[1:] == ["-P", "-m", "recall_mcp.server"]


def test_the_trust_variables_are_left_to_the_install_not_asserted_by_the_runtime() -> None:
    """Whether a tenant is served strictly is a property of what was calibrated and promoted.

    `wiring.server_blocks` decides it at install time from what actually happened. A runtime that
    set `RECALL_ENV` or `RECALL_TRUST_MODE` from a profile would either relax a gate the corpus has
    not earned, or refuse one it has.
    """
    from recall.desktop.runtime import LocalDatabaseRuntime

    runtime = LocalDatabaseRuntime(
        RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@127.0.0.1:5432/r")
    )

    env = runtime._env_for("default-docs")

    assert "RECALL_ENV" not in env
    assert "RECALL_TRUST_MODE" not in env


@pytest.mark.parametrize("operation", ["restart", "docker_stop", "local_stop"])
def test_closes_every_gateway_after_a_close_failure(
    operation: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recall.desktop import runtime as runtime_module

    closes = []
    first_error = RuntimeErrorBase("fixture close failed")

    class Gateway(FakeGateway):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def close(self) -> None:
            closes.append(self.name)
            if self.name == "first":
                raise first_error

    if operation == "local_stop":
        profile = RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://example@localhost/example")
    else:
        profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="fixture.yml")
    runtime = create_runtime(profile)
    runtime._gateways.update(first=Gateway("first"), second=Gateway("second"))
    if isinstance(runtime, DockerRuntime):
        runtime._services = frozenset({"recall-a-docs"})
    monkeypatch.setattr(
        runtime_module.subprocess, "run",
        lambda *args, **kwargs: pytest.fail("Compose started despite failed cleanup"),
    )

    with pytest.raises(RuntimeErrorBase) as error:
        if operation == "restart":
            runtime._compose("restart")
        else:
            runtime.stop()

    assert error.value is first_error
    assert closes == ["first", "second"]
    assert runtime._gateways == {}
    if operation == "restart":
        assert runtime._services is None


def test_closes_every_gateway_without_dropping_a_concurrent_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recall.desktop import runtime as runtime_module

    profile = RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://example@localhost/example")
    runtime = create_runtime(profile)
    closing = threading.Event()
    looking_up = threading.Event()
    created = threading.Event()
    new_gateway = FakeGateway()
    results = []

    class ClosingGateway(FakeGateway):
        def close(self) -> None:
            closing.set()
            assert looking_up.wait(5)
            assert not created.wait(0.5), "gateway factory ran during teardown"

    def new_session(*args, **kwargs):
        created.set()
        return new_gateway

    def lookup() -> None:
        if closing.wait(5):
            looking_up.set()
            results.append(runtime._gateway_for("new-tenant"))

    runtime._gateways["existing"] = ClosingGateway()
    monkeypatch.setattr(runtime_module, "SdkMcpGateway", new_session)
    thread = threading.Thread(target=lookup)
    thread.start()
    try:
        runtime.stop()
    finally:
        thread.join(5)

    assert not thread.is_alive()
    assert results == [new_gateway]
    assert runtime._gateways == {"new-tenant": new_gateway}


def test_local_gateway_transport_overrides_a_conflicting_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from recall.desktop.runtime import LocalDatabaseRuntime

    monkeypatch.setenv("RECALL_TRANSPORT", "streamable-http")
    profile = RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://example@localhost/example")
    runtime = LocalDatabaseRuntime(profile)
    effective = {**os.environ, **runtime._env_for("fixture")}
    assert effective["RECALL_TRANSPORT"] == "stdio"


def test_the_gateway_overlays_the_environment_rather_than_replacing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """⚠️ A replaced environment has no PATH, and the child then cannot start at all.

    The overlay is what lets one variable differ per tenant while everything the interpreter needs
    survives.
    """
    from recall.desktop.runtime import SdkMcpGateway

    monkeypatch.setenv("A_VARIABLE_THE_CHILD_NEEDS", "kept")
    gateway = SdkMcpGateway(
        RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@h/r"),
        command=["python", "-m", "recall_mcp.server"],
        env={"RECALL_TENANT": "mine"},
    )

    merged = dict(os.environ)
    merged.update(gateway.env or {})

    assert merged["A_VARIABLE_THE_CHILD_NEEDS"] == "kept"
    assert merged["RECALL_TENANT"] == "mine"


def test_an_untargeted_call_reaches_the_default_projects_server() -> None:
    """⛔ `list_tenants()` raised "runtime is not started" against a runtime that had started.

    The base `_call` reaches for `self.gateway`, and this runtime never sets it: it holds one
    gateway PER TENANT, because `RECALL_TENANT` is per-process. So every inherited method that does
    not name a tenant failed, on a runtime whose `start()` and `health()` both worked.

    Found by calling `list_tenants()` against a live server, not by the six tests of what this class
    builds — all of which passed. `DockerRuntime` avoids it for an unrelated reason: it overrides
    `list_tenants` to read the compose file and never reaches the base implementation.
    """
    from recall.desktop.runtime import LocalDatabaseRuntime

    calls: list[tuple[str, dict[str, object]]] = []

    class _Gateway:
        def __init__(self, tenant: str) -> None:
            self.tenant = tenant

        def call(self, name: str, arguments: dict[str, object]) -> object:
            calls.append((name, {"tenant": self.tenant, **arguments}))
            return {"tenants": ["alpha", "beta"]}

    runtime = LocalDatabaseRuntime(
        RuntimeProfile(
            mode=RuntimeMode.LOCAL_DATABASE,
            dsn="postgresql://u:p@127.0.0.1:5432/r",
            default_tenant="myproject",
        )
    )
    runtime._gateways["myproject"] = _Gateway("myproject")  # type: ignore[assignment]  # a test double in place of the real gateway

    assert runtime.list_tenants() == ["alpha", "beta"]
    assert calls == [("recall_tenants", {"tenant": "myproject"})], (
        "the call must be routed to the default project's server, not to a gateway that is None"
    )


# ----------------------------------------------------------------------------------------------
# The settings page: choosing a database
# ----------------------------------------------------------------------------------------------


def _settings_window(monkeypatch: pytest.MonkeyPatch, profile: RuntimeProfile) -> Any:
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    QApplication.instance() or QApplication([])
    return MainWindow(profile, runtime=DockerRuntime(profile))


def _offered_modes(window: Any) -> set[RuntimeMode]:
    # ⚠️ Converted back through `RuntimeMode`, because Qt stores a StrEnum as a plain `str`
    # and a set of strings never equals a set of enum members.
    return {RuntimeMode(window.mode_combo.itemData(i)) for i in range(window.mode_combo.count())}


def test_the_settings_page_offers_only_the_runtimes_it_can_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1434: a runtime offered with no field for what it needs could never be saved.

    Saving "A remote RE-call server" from a profile with no endpoint ended in "Could not save: a
    VPS MCP profile needs an endpoint", because the page has no endpoint field. Every runtime the
    page CAN save is still offered: the local database always, and the others once the profile
    carries their value.

    Red proof (2026-11-19, local offscreen Qt): with the `if self._can_configure(mode):` guard in
    `MainWindow._build_database_group` removed, the first assertion failed with VPS_MCP offered.
    """
    docker_only = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    window = _settings_window(monkeypatch, docker_only)
    try:
        assert _offered_modes(window) == {RuntimeMode.DOCKER, RuntimeMode.LOCAL_DATABASE}
        assert window._selected_mode() is RuntimeMode.DOCKER, "it must open on the real mode"
    finally:
        window.close()

    with_endpoint = replace(docker_only, endpoint="https://recall.example/mcp")
    window = _settings_window(monkeypatch, with_endpoint)
    try:
        assert _offered_modes(window) == set(RuntimeMode), "an endpoint on file makes remote saveable"
        window.mode_combo.setCurrentIndex(window.mode_combo.findData(RuntimeMode.VPS_MCP))
        saved: list[Any] = []
        monkeypatch.setattr(
            "recall.desktop.settings_page.save_profile", lambda profile, path=None: saved.append(profile)
        )
        window._save_database()
        assert [profile.mode for profile in saved] == [RuntimeMode.VPS_MCP]
        assert saved[0].endpoint == "https://recall.example/mcp", "Save keeps the endpoint on file"
    finally:
        window.close()


def test_the_connection_field_is_offered_only_where_it_means_something(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DSN box beside "managed Docker stack" invites a value that would be silently ignored."""
    window = _settings_window(
        monkeypatch,
        RuntimeProfile(
            mode=RuntimeMode.DOCKER,
            compose_file="docker-compose.desktop.yml",
            endpoint="https://recall.example/mcp",
        ),
    )
    try:
        assert window.dsn_edit.isEnabled() is False
        assert window.embedder_edit.isEnabled() is False

        window.mode_combo.setCurrentIndex(window.mode_combo.findData(RuntimeMode.LOCAL_DATABASE))
        assert window.dsn_edit.isEnabled() is True
        assert window.embedder_edit.isEnabled() is True
        assert window.test_database_button.isEnabled() is True

        window.mode_combo.setCurrentIndex(window.mode_combo.findData(RuntimeMode.VPS_MCP))
        assert window.dsn_edit.isEnabled() is False
        assert window.embedder_edit.isEnabled() is False
    finally:
        window.close()


def test_testing_a_connection_never_runs_on_the_gui_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """⛔ `probe_database` opens a network connection.

    An unreachable host takes its whole timeout to say so, and on the GUI thread that is the window
    frozen with nothing to distinguish it from a crash. The same reasoning, and the same defect,
    as provisioning.
    """
    window = _settings_window(
        monkeypatch,
        RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@127.0.0.1:1/r"),
    )
    try:
        def _never(*args: object, **kwargs: object) -> object:
            raise AssertionError("probe_database ran on the GUI thread; it must go through the pool")

        monkeypatch.setattr("recall.desktop.settings_page.probe_database", _never)
        dispatched: list[tuple[object, ...]] = []
        window._run = lambda fn, done, failed=None: dispatched.append((fn, done, failed))  # type: ignore[method-assign]  # a recording stub in place of the method for this test

        window._test_database()

        assert dispatched, "the probe must be handed to the worker pool"
        assert window.test_database_button.isEnabled() is False, "and the button disabled meanwhile"
    finally:
        window.close()


def test_an_empty_connection_string_is_refused_before_any_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cheapest possible check, and it must not reach the pool at all."""
    window = _settings_window(
        monkeypatch, RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@h/r")
    )
    try:
        window.dsn_edit.setText("   ")
        dispatched: list[object] = []
        window._run = lambda fn, done, failed=None: dispatched.append(fn)  # type: ignore[method-assign]  # a recording stub in place of the method for this test

        window._test_database()

        assert dispatched == [], "nothing should have been dispatched"
        assert "Enter a connection string" in window.database_status.text()
    finally:
        window.close()


def test_a_database_that_cannot_serve_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """⛔ Saving an unusable database is the silent-nothing failure with an extra step.

    The app restarts, the runtime fails, and the setting that caused it looks like the one the user
    deliberately chose. So the probe runs BEFORE the write, and a blocked report is reported rather
    than persisted.
    """
    from recall.wizard.database import DatabaseReport, Finding

    window = _settings_window(
        monkeypatch, RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@h/r")
    )
    try:
        saved: list[object] = []
        monkeypatch.setattr("recall.desktop.settings_page.save_profile", lambda profile, path=None: saved.append(profile))
        report = DatabaseReport(
            dsn="postgresql://u:p@h/r",
            findings=(
                Finding(
                    name="pgvector",
                    ok=False,
                    detail="the vector extension is not installed",
                    blocking=True,
                    advice="run CREATE EXTENSION vector",
                ),
            ),
        )

        window._save_checked(report, RuntimeMode.LOCAL_DATABASE, "postgresql://u:p@h/r", "fastembed")

        assert saved == [], "an unusable database must not be written to the profile"
        assert "Not saved" in window.database_status.text()
        assert "CREATE EXTENSION vector" in window.database_status.text(), (
            "the advice is the actionable half and must survive into the status"
        )
    finally:
        window.close()


def test_a_saved_profile_says_a_restart_is_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window built its runtime at startup and does not rebuild it.

    Reporting "saved" alone would leave the user watching the old runtime and concluding the
    setting did nothing.
    """
    window = _settings_window(
        monkeypatch, RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@h/r")
    )
    try:
        saved: list[Any] = []
        monkeypatch.setattr("recall.desktop.settings_page.save_profile", lambda profile, path=None: saved.append(profile))

        window._persist_profile(RuntimeMode.LOCAL_DATABASE, "postgresql://u:p@newhost/r", "fastembed")

        assert len(saved) == 1
        assert saved[0].dsn == "postgresql://u:p@newhost/r"
        assert saved[0].mode is RuntimeMode.LOCAL_DATABASE
        assert window.profile.dsn == "postgresql://u:p@newhost/r", "the window must hold the new one"
        assert "Restart" in window.database_status.text()
    finally:
        window.close()


def test_a_profile_that_cannot_be_written_is_reported_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read-only config directory must not leave the window claiming it saved."""
    window = _settings_window(
        monkeypatch, RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@h/r")
    )
    try:
        def _boom(profile: object, path: object = None) -> None:
            raise OSError(13, "Permission denied")

        monkeypatch.setattr("recall.desktop.settings_page.save_profile", _boom)

        window._persist_profile(RuntimeMode.LOCAL_DATABASE, "postgresql://u:p@newhost/r", "fastembed")

        assert "Could not save" in window.database_status.text()
        assert window.profile.dsn == "postgresql://u:p@h/r", "the window must keep the old profile"
        assert window.save_database_button.isEnabled() is True, "and offer another attempt"
    finally:
        window.close()


def test_no_settings_failure_puts_the_password_on_the_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """⛔ These two handlers carry an EXCEPTION, not a report.

    `probe_database` scrubs what it RETURNS, so the ordinary failures arrive clean. These fire when
    the probe itself raised, and the worker hands on a bare `str(exc)`. A comment here used to
    assert "Redacted" while nothing redacted anything, which is worse than no comment because it
    stops the next reader looking.

    The marker below is a placeholder, not a credential.
    """
    marker = "PLACEHOLDER-NOT-A-REAL-PASSWORD"
    dsn = f"postgresql://recall:{marker}@127.0.0.1:5432/recall"
    window = _settings_window(
        monkeypatch, RuntimeProfile(mode=RuntimeMode.LOCAL_DATABASE, dsn=dsn)
    )
    try:
        window.dsn_edit.setText(dsn)

        window._database_test_failed(f'could not parse "{dsn}"')
        assert marker not in window.database_status.text(), window.database_status.text()
        assert "***" in window.database_status.text()

        window._database_save_failed(f'could not parse "{dsn}"')
        assert marker not in window.database_status.text(), window.database_status.text()

        def _boom(profile: object, path: object = None) -> None:
            raise OSError(13, f'refusing to write "{dsn}"')

        monkeypatch.setattr("recall.desktop.settings_page.save_profile", _boom)
        window._persist_profile(RuntimeMode.LOCAL_DATABASE, dsn, "fastembed")
        assert marker not in window.database_status.text(), window.database_status.text()
    finally:
        window.close()


def test_an_update_without_a_digest_is_refused_not_silently_unverified() -> None:
    """A release whose metadata carries no sha256 used to be staged as if verified. An
    unverifiable installer is a refusal, indistinguishable from nothing else."""
    from recall.desktop.models import ReleaseInfo
    from recall.desktop.updates import UpdateError, download_and_verify

    release = ReleaseInfo(version="9.9.9", url="https://example.test/x.exe", sha256=None, asset_name="x.exe")
    with pytest.raises(UpdateError, match="no sha256"):
        download_and_verify(release, Path("unused-dir"))


class _InertUiRuntime:
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def health(self) -> dict[str, str]:
        return {"status": "ready"}
    def list_tenants(self) -> list[str]:
        return ["default"]
    def check_update(self) -> None:
        return None


def _shown_texts(widget: Any) -> list[str]:
    """Every label, button text and group title under `widget`, as a person would read them."""
    from PySide6.QtWidgets import QWidget

    texts: list[str] = []
    for child in [widget, *widget.findChildren(QWidget)]:
        for accessor in ("text", "title"):
            value = getattr(child, accessor, None)
            if callable(value):
                texts.append(str(value()).strip())
    return texts


@pytest.mark.parametrize(
    ("page", "text", "issue"),
    [
        (None, "CONFIG", "#1392"),
        (None, "Save configuration", "#1392"),
        ("settings_page", "Provider API keys", "#1399"),
        ("settings_page", "Save API keys", "#1399"),
        ("settings_page", "Language", "#1400"),
        ("calibration_page", "Cancel", "#1401"),
        ("settings_page", "Pinned RE-call version", "#1432"),
        ("settings_page", "Apply update", "#1431"),
    ],
)
def test_the_window_offers_no_control_whose_choice_reaches_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, page: str | None, text: str, issue: str
) -> None:
    """A control the desktop shows must change something; these changed nothing and are gone.

    Invariant: none of these controls is offered. Failure mode it catches: a control that
    looks active and does nothing. On master `63b7c3ea2` each one did exactly that:

    * #1392, the CONFIG page: embedder, reranker, judge, reasoning, models and arm were saved
      to `pipeline.json`, whose only reader was the page restoring its own widgets; the server
      the desktop launches gets the DSN and the tenant only (`runtime.py::_env_for`).
    * #1399, "Provider API keys": `_save_api_keys` kept the keys in a dict nothing read.
    * #1400, "Language": the choice set a status line; nothing is translated or saved.
    * #1401, the calibration page's "Cancel": refused while a calibration ran, the only time
      there was something to cancel, and otherwise only cleared the table selection.
    * #1432, "Pinned RE-call version": nothing wrote `pinned_version`, and neither the update
      check nor the update apply read it.
    * #1431, "Apply update": it restarted the stack on the images the compose file already
      pinned while saying "Applying RE-call <version>". Now "Restart stack (pinned images)",
      shown for the managed stack only (see the restart test below).

    Red proof for the #1432 and #1431 cases, 2026-11-19, local offscreen Qt against `2e546bec1`:
    both failed in `assert text not in shown`, because the settings page showed the row and the
    button. Production symbol targeted: `MainWindow._build_settings_page`.

    Red proof receipt ``desktop-inert-controls-01``, 2026-11-19: every case run against
    `63b7c3ea2` failed in its `assert text not in shown`, because the page showed that text.
    Production symbols targeted: `MainWindow._build_ui` (the CONFIG nav button and page),
    `MainWindow._build_settings_page` (keys and language groups) and
    `MainWindow._build_calibration_page` (`cancel_calibration_button`). Green after removal.
    Also carries the SPLADE assertion of the test it replaces (receipt
    ``desktop-no-splade-offer-01``, PR 1391), which is not red proof for this change.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    monkeypatch.setattr(profiles, "profile_path", lambda: tmp_path / "runtime.json")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml"),
        runtime=_InertUiRuntime(),
    )
    try:
        shown = _shown_texts(window if page is None else getattr(window, page))
        assert text not in shown, f"{issue}: {text!r} is still offered"
        assert not [t for t in _shown_texts(window) if "splade" in t.lower()]
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("enabled", [False, True])
def test_update_enabled_decides_whether_the_window_checks_for_updates_by_itself(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
) -> None:
    """`runtime.json`'s `update_enabled: false` stops the automatic release checks (#1407).

    Invariant: with `update_enabled` false the window neither checks when the runtime becomes
    ready nor runs the 6 hour timer; with it true it does both (the positive control, so the
    false case cannot pass by never checking at all). "Check for updates" on the Settings page
    still works either way, because pressing it is the user asking.
    Failure mode it catches: the field was loaded and never read, so a user who turned update
    checks off still had the app call GitHub on every start and every 6 hours.

    Red proof receipt ``desktop-update-enabled-01``, 2026-11-19: the `enabled=False` case run
    against `63b7c3ea2` failed in `assert scheduled == enabled`, because `_runtime_ready` queued
    `_check_update_safely` unconditionally. Production symbols targeted:
    `MainWindow._runtime_ready` and the `update_timer` start in `MainWindow._build_ui`.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    monkeypatch.setattr(profiles, "profile_path", lambda: tmp_path / "runtime.json")
    queued: list[Any] = []
    monkeypatch.setattr(MainWindow, "_run", lambda self, fn, *_args: queued.append(fn))
    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        RuntimeProfile(
            mode=RuntimeMode.DOCKER,
            compose_file="docker-compose.desktop.yml",
            update_enabled=enabled,
        ),
        runtime=_InertUiRuntime(),
    )
    try:
        queued.clear()
        window._runtime_ready(["default"])
        scheduled = window._check_update_safely in queued
        assert scheduled == enabled, queued
        assert window.update_timer.isActive() == enabled
    finally:
        window.close()
        app.processEvents()


def test_runtime_profile_carries_no_update_channel() -> None:
    """`update_channel` is gone from `runtime.json`: nothing read it (#1408).

    Invariant: a profile neither stores an update channel nor refuses a file that still has
    one. Failure mode it catches: `latest_release` always asks GitHub for the latest release,
    so a hand-edited `"update_channel": "beta"` was kept, written back, and ignored.

    Red proof receipt ``desktop-update-channel-01``, 2026-11-19: run against `63b7c3ea2` this
    failed in `assert "update_channel" not in written`, because `RuntimeProfile.to_dict`
    wrote the field. Production symbol targeted: `RuntimeProfile.update_channel`.
    """
    profile = RuntimeProfile.from_dict(
        {"mode": "docker", "compose_file": "docker-compose.desktop.yml", "update_channel": "beta"}
    )
    written = profile.to_dict()
    assert "update_channel" not in written, written
    assert not hasattr(profile, "update_channel")


# ----------------------------------------------------------------------------------------------
# Settings that did not reach what they claimed (#1429 to #1435)
# ----------------------------------------------------------------------------------------------


def _window(
    monkeypatch: pytest.MonkeyPatch, profile: RuntimeProfile, runtime: Any, **kwargs: Any
) -> Any:
    """A real window over `runtime`, whose `_run` calls straight through on this thread."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow

    QApplication.instance() or QApplication([])
    window = MainWindow(profile, runtime=runtime, **kwargs)

    def _run(fn: Any, done: Any, failed: Any = None) -> None:
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - the window's own worker hands on str(exc) too
            (failed or window._job_failed)(str(exc))
            return
        done(result)

    window._run = _run
    return window


_LOCAL = RuntimeProfile(
    mode=RuntimeMode.LOCAL_DATABASE, dsn="postgresql://u:p@127.0.0.1:5432/r", default_tenant="acme"
)


def test_save_writes_the_profile_the_app_was_opened_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#1433: Save under `recall-desktop --profile X` wrote the default `runtime.json`.

    Invariant: the file `--profile` names is the file Save writes, and `main` hands that path to
    the window. Failure mode: the next launch with `--profile X` read X again, so the saved mode
    and DSN never took effect after the page said to restart.

    Red proof (2026-11-19, local offscreen Qt): with `save_profile(updated, self._profile_path)`
    in `MainWindow._persist_profile` mutated back to `save_profile(updated)`, this failed in
    `assert chosen.exists()`; the save had gone to the default file.
    """
    from recall.desktop import main as desktop_main

    default = tmp_path / "default" / "runtime.json"
    chosen = tmp_path / "chosen.json"
    monkeypatch.setattr(profiles, "profile_path", lambda: default)
    profiles.save_profile(_LOCAL, chosen)

    launched: list[tuple[RuntimeProfile, Any]] = []
    monkeypatch.setattr(desktop_main, "run_app", lambda profile, path=None: launched.append((profile, path)) or 0)
    assert desktop_main.main(["--profile", str(chosen)]) == 0
    (opened, opened_path), = launched
    assert opened_path == chosen, "main must hand the window the file it read the profile from"

    chosen.unlink()
    window = _window(monkeypatch, opened, _InertUiRuntime(), profile_path=opened_path)
    try:
        window._persist_profile(RuntimeMode.LOCAL_DATABASE, "postgresql://u:p@newhost/r", "fastembed")
        assert chosen.exists(), "Save wrote somewhere other than the profile the app opened"
        assert json.loads(chosen.read_text(encoding="utf-8"))["dsn"] == "postgresql://u:p@newhost/r"
        assert not default.exists(), "and must leave the default profile alone"
    finally:
        window.close()


def test_the_restart_button_says_what_it_restarts_and_shows_only_for_the_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1431: "Apply update" said "Applying RE-call <version>" and applied no version.

    Invariant: the control is named for what it does (restart the stack on the images it already
    has), says on completion that no release was installed, is shown only where there is a
    stack to restart, and a newer release points at its installer. Failure mode: a page claiming
    an update it never applied, and a button that could only fail outside Docker.

    Red proof (2026-11-19, local offscreen Qt): with the `setVisible(isinstance(self.runtime,
    DockerRuntime))` line in `MainWindow._build_settings_page` deleted, this failed in
    `assert window.restart_stack_button.isHidden()` for the local database window.
    """
    from recall.desktop.models import ReleaseInfo

    restarts: list[str] = []

    class _Stack(DockerRuntime):
        def restart_with_pinned_images(self) -> dict[str, Any]:
            restarts.append("restart")
            return {"status": "ready"}

    docker = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    window = _window(monkeypatch, docker, _Stack(docker))
    try:
        assert not window.restart_stack_button.isHidden()
        assert window.restart_stack_button.text() == "Restart stack (pinned images)"
        window.restart_stack_button.click()
        assert restarts == ["restart"]
        assert "installs no new RE-call release" in window.update_result_label.text()

        window._update_checked(
            ReleaseInfo(version="999.0.0", url="https://example.invalid/x.zip", asset_name="x.zip")
        )
        assert "github.com/GiulioDER/RE-call/releases" in window.status.text()
        assert "Apply" not in window.status.text()
    finally:
        window.close()

    local = _window(monkeypatch, _LOCAL, create_runtime(_LOCAL))
    try:
        assert local.restart_stack_button.isHidden(), "nothing to restart outside the managed stack"
    finally:
        local.close()


def test_the_embedder_saved_in_settings_reaches_the_local_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#1429: the desktop's local database server got the DSN and the tenant only.

    Invariant: the embedder named on the Settings page is saved in the profile and reaches the
    environment `LocalDatabaseRuntime` starts each server with. Failure mode: the server fell
    back to its own default (`fastembed`) whatever the database was built with.

    Red proof (2026-11-19, local offscreen Qt): with the `env["RECALL_EMBEDDER"] = ...` line in
    `LocalDatabaseRuntime._env_for` deleted, this failed in the `RECALL_EMBEDDER` assertion.
    """
    target = tmp_path / "runtime.json"
    window = _window(monkeypatch, _LOCAL, _InertUiRuntime(), profile_path=target)
    try:
        window._persist_profile(RuntimeMode.LOCAL_DATABASE, _LOCAL.dsn, "voyage:voyage-4")
    finally:
        window.close()

    saved = profiles.load_profile(target)
    assert saved is not None and saved.embedder == "voyage:voyage-4"
    env = create_runtime(saved)._env_for("acme-docs")  # type: ignore[attr-defined]  # _env_for is on the concrete manager, not the type create_runtime returns
    assert env.get("RECALL_EMBEDDER") == "voyage:voyage-4", env
    assert "RECALL_EMBEDDER" not in create_runtime(_LOCAL)._env_for("acme-docs"), (  # type: ignore[attr-defined]  # _env_for is on the concrete manager, not the type create_runtime returns
        "an unnamed embedder stays with the environment the app was started from"
    )


def test_test_connection_runs_the_embedder_check_its_label_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1430: "Test connection" promised an embedder check and passed no dimension.

    Invariant: Test and Save probe with the named embedder's dimension, and the label claims only
    what the probe checks. Failure mode: `probe_database(dsn, require_create=False)` with no
    `expected_dimension` could not compare the index with anything, while the label said it did,
    and named a create check that `require_create=False` skips.

    Red proof (2026-11-19, local offscreen Qt): with `expected_dimension=dimension` removed from
    `MainWindow._probe`, this failed in `assert probed == [1024]` (it was `[None]`).
    """
    # Before the patches below, which import `recall.desktop.settings_page` and so need PySide6;
    # the jobs without the desktop extra must skip here rather than fail on that import.
    pytest.importorskip("PySide6")
    probed: list[Any] = []

    class _Report:
        usable = True

        def render(self) -> str:
            return "rendered report"

    def _probe(dsn: str, *, expected_dimension: int | None = None, require_create: bool = True) -> Any:
        probed.append(expected_dimension)
        return _Report()

    monkeypatch.setattr("recall.desktop.settings_page.probe_database", _probe)
    monkeypatch.setattr(
        "recall.desktop.settings_page._dimension_for",
        lambda embedder: 1024 if embedder == "voyage:voyage-4" else None,
    )
    window = _window(monkeypatch, _LOCAL, _InertUiRuntime())
    try:
        window.mode_combo.setCurrentIndex(window.mode_combo.findData(RuntimeMode.LOCAL_DATABASE))
        assert "create tables" not in window.database_status.text()
        assert "embedder" in window.database_status.text()

        window.embedder_edit.setText("voyage:voyage-4")
        window._test_database()
        assert probed == [1024]
        assert window.database_status.text() == "rendered report"

        window.embedder_edit.setText("no-such-embedder")
        window._test_database()
        assert probed == [1024], "an unresolvable embedder must not be probed as if it matched"
        assert "could not be resolved" in window.database_status.text()
    finally:
        window.close()


def test_changing_database_clears_wizard_server_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Per-tenant trust and model choices belong to the database the wizard configured.

    Red proof with the old MainWindow._persist_profile: it carried the entire mapping to
    a different DSN and failed the assertion that the saved mapping was empty.
    """
    from dataclasses import replace

    from recall.desktop.profiles import load_profile

    path = tmp_path / "runtime.json"
    profile = replace(
        _LOCAL,
        embedder="fastembed",
        server_env_by_tenant={
            "acme-docs": {
                "RECALL_INDEX_MODE": "generation",
                "RECALL_TRUST_MODE": "development",
                "RECALL_EMBED_PROFILE": "qwen3-embedding-0.6b-384-v1",
            },
        },
    )
    window = _window(monkeypatch, profile, _InertUiRuntime(), profile_path=path)
    try:
        window._persist_profile(RuntimeMode.LOCAL_DATABASE, "postgresql://u:p@127.0.0.1/other", "fastembed")
        saved = load_profile(path)
        assert saved is not None
        assert saved.server_env_by_tenant == {}
    finally:
        window.close()


def test_settings_use_the_saved_embedding_profile_until_the_embedder_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Probe with the installed model, then keep routing while applying an explicit model change.

    Red proof: the old MainWindow._probe failed the first comparison with [None]. Restoring
    the old _persist_profile separately failed the final comparison by keeping the old profile.
    """
    pytest.importorskip("PySide6")
    from dataclasses import replace
    from types import SimpleNamespace

    from recall.desktop.profiles import load_profile

    routes = {"RECALL_INDEX_MODE": "generation", "RECALL_TRUST_MODE": "strict"}
    model = "qwen3-embedding-0.6b-384-v1"
    profile = replace(
        _LOCAL, embedder="fastembed",
        server_env_by_tenant={"acme-docs": {**routes, "RECALL_EMBED_PROFILE": model}},
    )
    seen: list[str | None] = []

    def dimension(embedder: str, *, env: dict[str, str] | None = None) -> int:
        seen.append((env or {}).get("RECALL_EMBED_PROFILE"))
        return 384

    monkeypatch.setattr("recall.desktop.settings_page._dimension_for", dimension)
    monkeypatch.setattr(
        "recall.desktop.settings_page.probe_database",
        lambda *args, **kwargs: SimpleNamespace(usable=True),
    )
    path = tmp_path / "runtime.json"
    window = _window(monkeypatch, profile, _InertUiRuntime(), profile_path=path)
    try:
        window._save_database()
        assert seen == [model]
        window.embedder_edit.setText("hashing")
        window._save_database()
        assert seen == [model, ""]
        saved = load_profile(path)
        assert saved is not None
        assert saved.server_env_by_tenant == {"acme-docs": {**routes, "RECALL_EMBED_PROFILE": ""}}
    finally:
        window.close()


def test_add_project_names_the_runtime_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1435: "+ Add project" said a remote server had to hold the scope, in local mode too.

    Invariant: in local database mode the message names this database and the corpora indexing
    writes there; on a remote server it says the scope has to exist on that server. Failure
    mode: a local user told to create a scope on a remote server they do not have.

    Red proof (2026-11-19, local offscreen Qt): with the `isinstance(self.runtime,
    LocalDatabaseRuntime)` branch of `MainWindow._provision_project` deleted, this failed in
    `assert "remote" not in text`.
    """
    window = _window(monkeypatch, _LOCAL, create_runtime(_LOCAL))
    try:
        window._provision_project("alpha")
        text = window.status.text()
        assert "remote" not in text, text
        assert "this database" in text and "alpha-docs" in text
    finally:
        window.close()

    remote = RuntimeProfile(mode=RuntimeMode.VPS_MCP, endpoint="https://recall.example/mcp")
    window = _window(monkeypatch, remote, create_runtime(remote))
    try:
        window._provision_project("alpha")
        assert "remote server" in window.status.text()
    finally:
        window.close()


def test_runtime_profile_carries_no_pinned_version() -> None:
    """#1432: `pinned_version` pinned nothing, so it is gone, and an old file still loads.

    Red proof (2026-11-19): against `2e546bec1` this failed in `assert "pinned_version" not in
    written`, because `RuntimeProfile.to_dict` wrote the field.
    """
    profile = RuntimeProfile.from_dict(
        {"mode": "docker", "compose_file": "docker-compose.desktop.yml", "pinned_version": "0.9.0"}
    )
    written = profile.to_dict()
    assert "pinned_version" not in written, written
    assert not hasattr(profile, "pinned_version")


def test_building_a_window_over_a_real_docker_runtime_runs_no_docker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A window test must never start a real stack, which `tests/conftest.py::_no_real_docker` enforces.

    Invariant: the runtime start that `MainWindow._build_ui` schedules reaches the refusal, not
    docker, and the window reports it as an unavailable runtime. Failure mode: building any window
    over a real `DockerRuntime` ran `docker compose up -d --wait`; measured 2026-11-19, one local
    run left a five-container stack and two volumes up for an hour.

    The compose file is a path that does not exist, so even without the guard nothing could start.

    Red proof (2026-11-19, local offscreen Qt): with `@pytest.fixture(autouse=True)` removed from
    `_no_real_docker`, this failed in the `REAL_DOCKER_REFUSED in status` assertion; real docker
    ran and the status read "`docker compose up` failed: compose file ... is invalid" (the file is
    absent).
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from recall.desktop.ui import MainWindow
    from tests.conftest import REAL_DOCKER_REFUSED

    profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file=str(tmp_path / "absent.yml"))
    app = QApplication.instance() or QApplication([])
    window = MainWindow(profile, runtime=DockerRuntime(profile))
    try:
        assert window.pool.waitForDone(30000), "the start the window scheduled never finished"
        app.processEvents()
        status = window.status.text()
        assert "Runtime unavailable" in status, status
        assert REAL_DOCKER_REFUSED in status, status
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize(
    ("raw", "expected"), [(False, False), (True, True), ("false", False), ("0", False), ("true", True)]
)
def test_update_enabled_is_read_strictly(raw: object, expected: bool) -> None:
    """Invariant: `update_enabled` in runtime.json is a boolean; the word "false" turns the checks off.

    Failure mode (CCA ENV-004, run 20261119T182325Z): since #1414 this field decides whether the
    app makes its own release checks, and `bool("false")` is True, so a hand-written "false"
    left them running.

    Red proof, 2026-11-19, against `RuntimeProfile.from_dict` at cb289667c (`bool(...)`): the
    "false" and "0" cases failed at `assert True is False`.
    """
    profile = RuntimeProfile.from_dict(
        {"mode": "docker", "compose_file": "docker-compose.desktop.yml", "update_enabled": raw}
    )
    assert profile.update_enabled is expected


@pytest.mark.parametrize("raw", ["sometimes", None])
def test_an_update_enabled_that_is_not_a_boolean_turns_the_checks_off(raw: object) -> None:
    """A value that is not a boolean fails closed, and the rest of the profile is kept.

    Raising here would make `load_profile` replace the whole profile with a default whose checks
    are on, the opposite of what the setting is for. Red proof, 2026-11-19, against
    `RuntimeProfile.from_dict` at cb289667c (`bool(...)`): the "sometimes" case failed at
    `assert True is False`; `None` passed there, as `bool(None)` is False.
    """
    profile = RuntimeProfile.from_dict(
        {"mode": "docker", "compose_file": "docker-compose.desktop.yml", "update_enabled": raw}
    )
    assert profile.update_enabled is False
    assert profile.compose_file == "docker-compose.desktop.yml"
