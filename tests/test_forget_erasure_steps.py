"""The steps `recall.memory_lifecycle._forget_memory_unlocked` takes, and the result it reports.

Every collaborator past the resolution is replaced by a recorder, so each test pins the whole
call sequence (what runs, in what order, with what), the rows a store keeps, and the full
`ForgetResult`, message included. The stores are fakes of the shape the function reads; the real
stores' erasure is covered by the DB and lite tests this file sits beside (`test_forget*.py`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from recall.atomic_rescue import AtomicRescueArtifactError
from recall.cache import EMBEDDING_TEXT_DIGEST_KEY, text_digest
from recall.generation_store import GenerationStore
from recall.lite import LiteStore
from recall.rescue_build import RescueRoots
from recall import memory_lifecycle as lifecycle
from recall.memory_lifecycle import ErasureNotAuthorized, ErasureRequestInvalid, _forget_memory_unlocked

Text = tuple[str, dict[str, Any]]

ROWS: dict[str, list[Text]] = {
    "a.md": [("alpha one", {}), ("alpha two", {EMBEDDING_TEXT_DIGEST_KEY: "ctx-a"})],
    "b.md": [("beta", {})],
}
A_DIGESTS = frozenset({text_digest("alpha one"), text_digest("alpha two"), "ctx-a"})


class _Rows:
    """A store's rows by source, and the reads and deletes the erasure makes of them."""

    tenant = "acme"
    table = "chunks_main"

    def setup(
        self,
        log: list[tuple[Any, ...]],
        rows: dict[str, list[Text]],
        *,
        files: dict[str, str] | None = None,
        recorded: dict[str, str] | None = None,
        journals: tuple[str, ...] = (),
        table: str = "chunks_main",
    ) -> None:
        self.log = log
        self.rows = {source: list(texts) for source, texts in rows.items()}
        self.files = files or {}
        self.recorded = recorded or {}
        self.journals = set(journals)
        self.table = table

    def sources_for_identifiers(self, names: list[str]) -> dict[str, list[str]]:
        resolved = {
            name: [source for source in self.rows if name in (source, self.files.get(source))]
            for name in names
        }
        return {name: sources for name, sources in resolved.items() if sources}

    def recorded_sources_for_identifiers(self, names: list[str]) -> dict[str, list[str]]:
        return {name: [self.recorded[name]] for name in names if name in self.recorded}

    def pruned_sources_for_erasure(self, names: list[str]) -> dict[str, list[str]]:
        return {}

    def texts_for_sources(self, sources: list[str]) -> list[Text]:
        self.log.append(("texts", self.table, tuple(sources)))
        return [text for source in sources for text in self.rows.get(source, [])]

    def delete_sources(self, sources: list[str], withdraw: bool = False, **options: Any) -> int:
        self.log.append(("delete", tuple(sources), withdraw, tuple(sorted(options))))
        return sum(len(self.rows.pop(source, [])) for source in sources)

    def delete_sources_across(self, tables: list[str], sources: list[str], withdraw: bool = False) -> int:
        self.log.append(("delete_across", tuple(tables), tuple(sources), withdraw))
        return sum(len(self.rows.pop(source, [])) for source in sources)

    def append_audit_event(self, event: str, payload: dict[str, Any], *, source_uri: str, event_id: str) -> None:
        self.log.append(("journal", event, source_uri, tuple(payload["index_roots"])))

    def recorded_memo_journals(self, names: list[str]) -> list[str]:
        return [name for name in names if name in self.journals]

    def recorded_memo_journal_roots(self, sources: list[str]) -> dict[str, list[str]]:
        return {}

    def erasure_subjects(self, sources: list[str], *, recorded: bool) -> dict[str, set[str]]:
        return {source: {source} for source in sources}

    def _erasure_subject_rows(self, sources: list[str]) -> list[tuple[str, str, str]]:
        return [(source, source, "digest") for source in sources if source in self.rows]


class _Rescue:
    """The atomic rescue a `RescueStore` keeps: each roots lookup answers the next of `lookups`."""

    lookups: list[RescueRoots]
    rescue_outcome: tuple[int, int, list[str]] | BaseException = (0, 0, [])

    def atomic_rescue_roots(self, env: Any) -> RescueRoots:
        self.log.append(("roots",))  # type: ignore[attr-defined]  # attr-defined: _Rows.setup sets log on the same instance
        return self.lookups.pop(0) if len(self.lookups) > 1 else self.lookups[0]

    def erase_atomic_rescue(self, roots: list[Path], texts: list[str], sources: list[str]) -> tuple[int, int, list[str]]:
        self.log.append(("rescue", tuple(roots), tuple(texts), tuple(sources)))  # type: ignore[attr-defined]  # attr-defined: as above
        if isinstance(self.rescue_outcome, BaseException):
            raise self.rescue_outcome
        return self.rescue_outcome


class PlainStore(_Rows):
    def sources_once_named(self, names: Sequence[str]) -> dict[str, set[str]]:
        return {}

    sources_forgotten_as = sources_once_named


class RescueFake(_Rescue, PlainStore):
    pass


class LiteFake(_Rescue, _Rows, LiteStore):
    def __init__(self) -> None:
        pass

    def _sources_recorded_as(self, names: Sequence[str], event_types: Sequence[str]) -> dict[str, set[str]]:
        return {}


class GenerationFake(_Rescue, _Rows, GenerationStore):
    """A generation store whose delete commits source by source, and can fail after `fail_after`."""

    fail_after: int | None = None
    late_text: Text | None = None

    def __init__(self) -> None:
        pass

    def delete_sources(self, sources: list[str], withdraw: bool = False, **options: Any) -> int:
        self.log.append(("delete", tuple(sources), withdraw, tuple(sorted(options))))
        erased: list[Text] = options["erased_texts"]
        removed = 0
        for done, source in enumerate(sources):
            if done == self.fail_after:
                raise RuntimeError("delete failed mid-way")
            texts = self.rows.pop(source, [])
            erased.extend(texts)
            removed += len(texts)
        if self.late_text is not None:
            erased.append(self.late_text)
        return removed


class FakeErasure:
    def __init__(self, log: list[tuple[Any, ...]], retract: int | Exception, redact: int | Exception) -> None:
        self.log, self.outcomes = log, {"retract": retract, "redact": redact}
        self.shared_names: dict[str, set[str]] = {}
        self.untraced: set[str] = set()

    def _run(self, step: str) -> int:
        self.log.append((step,))
        outcome = self.outcomes[step]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def retract(self) -> int:
        return self._run("retract")

    def redact(self) -> int:
        return self._run("redact")


class GraphFailed(RuntimeError):
    def __init__(self, unreached: list[str]) -> None:
        super().__init__("graph failed")
        self.unreached = unreached


class Steps:
    """What each collaborator after the resolution answers; an exception is raised instead."""

    def __init__(self, log: list[tuple[Any, ...]]) -> None:
        self.log = log
        self.plan: Callable[[], FakeErasure | None] | Exception = lambda: None
        self.scrub: int | Exception = 0
        self.staged: int | Exception = 0
        self.cache: tuple[int, int] | Exception = (0, 0)
        self.graph: tuple[int, list[str]] | Exception = (0, [])
        self.memo_requests: int | Exception = 0

    def answer(self, step: str, *record: Any) -> Any:
        self.log.append((step, *record))
        outcome = getattr(self, step)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def scrub_pending(self, names: list[str]) -> int:
        return int(self.answer("scrub", tuple(names)))


@pytest.fixture
def log() -> list[tuple[Any, ...]]:
    return []


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch, log: list[tuple[Any, ...]]) -> Steps:
    import recall.lite.assistant_memos as assistant_memos
    import recall_mcp.settings as settings

    steps = Steps(log)

    def plan(
        store: Any, shadow: Any, requested: list[str], to_delete: list[str], withdraw: bool = False,
        ledger: Any = None, may_use: Any = None,
    ) -> Any:
        log.append(("plan", tuple(requested), tuple(to_delete), withdraw))
        if isinstance(steps.plan, Exception):
            raise steps.plan
        return steps.plan()

    monkeypatch.setattr(lifecycle, "_forget_retractions", plan)
    monkeypatch.setattr(lifecycle, "delete_staged_sources", lambda tenant, sources: steps.answer("staged", tenant, tuple(sources)))
    monkeypatch.setattr(lifecycle, "erase_cached_digests", lambda digests: steps.answer("cache", frozenset(digests)))
    monkeypatch.setattr(lifecycle, "_erase_compiled_graph", lambda store, names: steps.answer("graph", tuple(names)))
    monkeypatch.setattr(
        assistant_memos, "forget_memo_requests",
        lambda sources, index_roots=None: steps.answer("memo_requests", tuple(sources)),
    )
    monkeypatch.setattr(assistant_memos, "is_assistant_memo", lambda source: source.endswith(".memo.md"))
    monkeypatch.setattr(settings, "runtime_environment", lambda: {})
    return steps


def _raised(call: Callable[[], object]) -> BaseException | None:
    """The exception `call` raised, or None: a refusal that does not happen fails an assertion."""
    try:
        call()
    except Exception as exc:
        return exc
    return None


def _result(**fields: Any) -> dict[str, Any]:
    base = {
        "chunks_removed": 0, "sources_removed": [], "sources_not_found": [], "message": "",
        "outbox_events_scrubbed": 0, "staged_files_removed": 0, "facts_retracted": 0, "facts_redacted": 0,
    }
    unknown = set(fields) - set(base)
    assert not unknown, unknown
    return {**base, **fields}


def test_a_forget_runs_every_step_in_order_and_reports_each(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    store = PlainStore()
    store.setup(log, ROWS)
    steps.plan = lambda: FakeErasure(log, 2, 1)
    steps.scrub, steps.staged, steps.cache, steps.graph = 3, 1, (4, 0), (2, [])

    result = _forget_memory_unlocked(store, ["a.md", "gone.md", "a.md"], scrub_pending=steps.scrub_pending)  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert log == [
        ("plan", ("a.md", "gone.md"), ("a.md",), False),
        ("texts", "chunks_main", ("a.md",)),
        ("delete", ("a.md",), False, ()),
        ("scrub", ("a.md", "gone.md")),
        ("retract",),
        ("redact",),
        ("staged", "acme", ("a.md",)),
        ("cache", A_DIGESTS),
        ("graph", ("a.md", "gone.md")),
        ("memo_requests", ("a.md",)),
    ]
    assert set(store.rows) == {"b.md"}
    assert result.model_dump() == _result(
        chunks_removed=2, sources_removed=["a.md"], sources_not_found=["gone.md"],
        outbox_events_scrubbed=3, staged_files_removed=1, facts_retracted=2, facts_redacted=1,
        message=(
            "Forgot 2 chunk(s) from 1 source(s); 1 source(s) not found: gone.md."
            " Scrubbed 3 pending replay record(s)."
            " Retracted 2 fact(s) that no other memo currently supports."
            " Erased the values of 1 fact(s) from the fact ledger."
            " Removed 1 staged upload file(s)."
            " Erased 4 cached embedding(s) of the deleted text."
            " Removed 2 compiled graph artifact(s) quoting the deleted text."
        ),
    )


def test_a_forget_by_the_file_name_erases_the_source_it_names(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    store = PlainStore()
    store.setup(log, {"/root/notes/a.md": ROWS["a.md"], "b.md": ROWS["b.md"]}, files={"/root/notes/a.md": "notes/a.md"})

    result = _forget_memory_unlocked(store, ["notes/a.md"])  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert log == [
        ("plan", ("notes/a.md",), ("/root/notes/a.md",), False),
        ("texts", "chunks_main", ("/root/notes/a.md",)),
        ("delete", ("/root/notes/a.md",), False, ()),
        ("staged", "acme", ("/root/notes/a.md",)),
        ("cache", A_DIGESTS),
        ("graph", ("/root/notes/a.md", "notes/a.md")),
        ("memo_requests", ("/root/notes/a.md",)),
    ]
    assert set(store.rows) == {"b.md"}
    assert result.model_dump() == _result(
        chunks_removed=2, sources_removed=["notes/a.md"], message="Forgot 2 chunk(s) from 1 source(s).",
    )


def test_a_forget_that_finds_nothing_deletes_nothing_and_still_sweeps_by_name(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    store = PlainStore()
    store.setup(log, ROWS)

    result = _forget_memory_unlocked(store, ["gone.md"], scrub_pending=steps.scrub_pending)  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert log == [
        ("plan", ("gone.md",), (), False),
        ("scrub", ("gone.md",)),
        ("staged", "acme", ()),
        ("cache", frozenset()),
        ("graph", ("gone.md",)),
        ("memo_requests", ()),
    ]
    assert set(store.rows) == {"a.md", "b.md"}
    assert result.model_dump() == _result(
        sources_not_found=["gone.md"], message="No matching source(s) found — nothing deleted: gone.md.",
    )


def test_an_ambiguous_name_is_refused_before_any_step(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    store = PlainStore()
    store.setup(log, {"/x/a.md": ROWS["a.md"], "/y/a.md": ROWS["b.md"]}, files={"/x/a.md": "a.md", "/y/a.md": "a.md"})

    error = _raised(lambda: _forget_memory_unlocked(store, ["a.md"]))  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert isinstance(error, ErasureRequestInvalid) and "'a.md' is ambiguous" in str(error)
    assert log == []
    assert set(store.rows) == {"/x/a.md", "/y/a.md"}


def test_a_resolved_source_the_policy_denies_is_refused_before_any_step(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    class Decision:
        def __init__(self, allowed: bool) -> None:
            self.allowed = allowed

    class Policy:
        digest = "digest"

        def decide(self, name: str, context: Any) -> Decision:
            return Decision(not name.startswith("/secret/"))

    class Context:
        tenant = "acme"

    store = PlainStore()
    store.setup(log, {"/secret/a.md": ROWS["a.md"]}, files={"/secret/a.md": "a.md"})

    error = _raised(
        lambda: _forget_memory_unlocked(store, ["a.md"], security_policy=Policy(), security_context=Context())  # type: ignore[arg-type]  # arg-type: fakes of the store, policy and context
    )

    assert isinstance(error, ErasureNotAuthorized) and "'a.md' is not authorized" in str(error)
    assert log == []
    assert set(store.rows) == {"/secret/a.md"}


def test_a_failed_fact_plan_deletes_nothing(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    store = PlainStore()
    store.setup(log, ROWS)
    steps.plan = RuntimeError("ledger unreachable")

    error = _raised(lambda: _forget_memory_unlocked(store, ["a.md"]))  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert isinstance(error, RuntimeError) and str(error) == "ledger unreachable"
    assert log == [("plan", ("a.md",), ("a.md",), False)]
    assert set(store.rows) == {"a.md", "b.md"}


def test_every_failure_after_the_delete_is_reported_and_the_later_steps_still_run(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    """red_proofs.toml#forget-retry-advice-omits-the-file-name,
    red_proofs.toml#memo-request-retry-advice-omits-the-path"""
    store = PlainStore()
    store.setup(log, ROWS)
    steps.plan = lambda: FakeErasure(log, RuntimeError("retract"), 7)
    steps.scrub = RuntimeError("scrub")
    steps.staged = RuntimeError("staged")
    steps.cache = RuntimeError("cache")
    steps.graph = GraphFailed(["/graph/root"])
    steps.memo_requests = RuntimeError("memo")

    result = _forget_memory_unlocked(  # type: ignore[arg-type]  # arg-type: a fake of the store's shape
        store, ["a.md"], scrub_pending=steps.scrub_pending, name_rescue_roots=False,
    )

    assert log == [
        ("plan", ("a.md",), ("a.md",), False),
        ("texts", "chunks_main", ("a.md",)),
        ("delete", ("a.md",), False, ()),
        ("scrub", ("a.md",)),
        ("retract",),
        ("staged", "acme", ("a.md",)),
        ("cache", A_DIGESTS),
        ("graph", ("a.md",)),
        ("memo_requests", ("a.md",)),
    ]
    assert set(store.rows) == {"b.md"}
    assert result.model_dump() == _result(
        chunks_removed=2, sources_removed=["a.md"],
        outbox_events_scrubbed=-1, staged_files_removed=-1, facts_retracted=-1, facts_redacted=-1,
        message=(
            "Forgot 2 chunk(s) from 1 source(s)."
            " WARNING: the chunk deletion succeeded but scrubbing the migration outbox failed; "
            "re-run this forget before the next replay or the text may be restored."
            " WARNING: retracting the facts these sources supported failed; re-run this forget "
            "with the same source names, with the memo's full source path if a name is refused because another memo had it, or with its file name if the path is refused and no other memo has or had that name, "
            "or recall_current_facts keeps listing them."
            " WARNING: erasing the fact values these sources supplied failed, so they stay in the "
            "fact ledger; re-run this forget with the same source names, with the memo's full source path if a name is refused because another memo had it, or with its file name if the path is refused and no other memo has or had that name, "
            "to erase them."
            " WARNING: the chunk deletion succeeded but staged upload cleanup failed; "
            "remove the surviving staged files before the next index or the text may be restored."
            " WARNING: the chunk deletion succeeded but erasing their vectors from the embedding "
            "cache failed, so it still holds them, and a re-run finds no rows to erase them by; "
            "delete the cache file (RECALL_EMBED_CACHE, or the platform default), which costs "
            "only a re-embed."
            " WARNING: the chunk deletion succeeded but erasing them from the compiled graph failed, "
            "so records quoting them may remain under RECALL_COMPILED_GRAPH_ARTIFACT_ROOT; re-run this forget "
            "naming the 1 source name(s) the server log names."
            " WARNING: compiled graph roots that are not usable or not reachable from this host "
            "(configured or recorded by a build) were not erased, so records quoting the deleted "
            "text may remain there: 1 root(s) the server log names."
            " WARNING: the chunk deletion succeeded but erasing the memo request journal failed, "
            "so it still holds hashes of the memo; repeat this forget or withdrawal with the memo's full source "
            "path, which a source policy, if there is one, must allow; its file name may not complete this step."
        ),
    )


def test_a_failed_graph_erasure_names_its_sources_and_roots_to_a_local_caller(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = PlainStore()
    store.setup(log, ROWS)
    steps.graph = GraphFailed(["/graph/root"])

    result = _forget_memory_unlocked(store, ["a.md", "gone.md"])  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert result.message == (
        "Forgot 2 chunk(s) from 1 source(s); 1 source(s) not found: gone.md."
        " WARNING: the chunk deletion succeeded but erasing them from the compiled graph failed, "
        "so records quoting them may remain under RECALL_COMPILED_GRAPH_ARTIFACT_ROOT; re-run this forget "
        "naming a.md, gone.md."
        " WARNING: compiled graph roots that are not usable or not reachable from this host "
        "(configured or recorded by a build) were not erased, so records quoting the deleted "
        "text may remain there: /graph/root."
    )


def test_unreached_graph_roots_are_reported_after_a_graph_erasure_that_ran(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = PlainStore()
    store.setup(log, ROWS)
    steps.graph = (1, ["/far/root"])
    steps.cache = (0, 5)

    result = _forget_memory_unlocked(store, ["a.md"])  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert result.message == (
        "Forgot 2 chunk(s) from 1 source(s)."
        " WARNING: the embedding cache holds 5 embedding(s) that "
        "record no digest of their text (written by 0.15.0 or earlier), which a forget cannot "
        "find, so the deleted text's vectors may be among them; delete the cache file "
        "(RECALL_EMBED_CACHE, or the platform default) once to clear them, which costs only "
        "a re-embed."
        " Removed 1 compiled graph artifact(s) quoting the deleted text."
        " WARNING: compiled graph roots that are not usable or not reachable from this host "
        "(configured or recorded by a build) were not erased, so records quoting the deleted "
        "text may remain there: /far/root."
    )


def test_a_withdrawal_passes_withdraw_to_every_step_and_says_withdrew(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    """red_proofs.toml#withdraw-retry-advice-omits-the-path"""
    store = PlainStore()
    store.setup(log, ROWS)
    steps.plan = lambda: FakeErasure(log, 1, RuntimeError("redact"))

    result = _forget_memory_unlocked(store, ["a.md"], withdraw=True)  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert log == [
        ("plan", ("a.md",), ("a.md",), True),
        ("texts", "chunks_main", ("a.md",)),
        ("delete", ("a.md",), True, ()),
        ("retract",),
        ("redact",),
        ("staged", "acme", ("a.md",)),
        ("cache", A_DIGESTS),
        ("graph", ("a.md",)),
        ("memo_requests", ("a.md",)),
    ]
    assert result.model_dump() == _result(
        chunks_removed=2, sources_removed=["a.md"], facts_retracted=1, facts_redacted=-1,
        message=(
            "Withdrew 2 chunk(s) from 1 source(s)."
            " Withdrew 1 fact(s) that no other memo currently supports."
            " WARNING: erasing the fact values these sources supplied failed, so they stay in the "
            "fact ledger; re-run this withdraw with the same source names, with the memo's full source path if a name is refused because another memo had it, or with its file name if the path is refused and no other memo has or had that name, "
            "to erase them."
        ),
    )


def test_a_withdrawal_reaches_a_memo_gone_earlier_by_its_recorded_name(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    """red_proofs.toml#withdraw-retry-advice-omits-the-path"""
    store = PlainStore()
    store.setup(log, {"b.md": ROWS["b.md"]}, recorded={"old.md": "/root/old.md"})
    steps.plan = lambda: FakeErasure(log, RuntimeError("withdraw"), 0)

    result = _forget_memory_unlocked(store, ["old.md"], withdraw=True)  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert log == [
        ("plan", ("old.md",), ("/root/old.md",), True),
        ("texts", "chunks_main", ("/root/old.md",)),
        ("delete", ("/root/old.md",), True, ()),
        ("retract",),
        ("staged", "acme", ("/root/old.md",)),
        ("cache", frozenset()),
        ("graph", ("/root/old.md", "old.md")),
        ("memo_requests", ("/root/old.md",)),
    ]
    assert set(store.rows) == {"b.md"}
    assert result.model_dump() == _result(
        sources_removed=["old.md"], facts_retracted=-1, facts_redacted=-1,
        message=(
            "Withdrew 0 chunk(s) from 1 source(s)."
            " WARNING: withdrawing the facts these sources supported failed; re-run this "
            "withdraw with the same source names, with the memo's full source path if a name is refused because another memo had it, or with its file name if the path is refused and no other memo has or had that name, "
            "or recall_current_facts keeps their state."
            " WARNING: erasing the fact values these sources supplied failed, so they stay in the "
            "fact ledger; re-run this withdraw with the same source names, with the memo's full source path if a name is refused because another memo had it, or with its file name if the path is refused and no other memo has or had that name, "
            "to erase them."
        ),
    )


def test_a_forget_never_reaches_a_recorded_name(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    store = PlainStore()
    store.setup(log, {}, recorded={"old.md": "/root/old.md"})

    result = _forget_memory_unlocked(store, ["old.md"])  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert result.sources_not_found == ["old.md"]
    assert ("delete", ("/root/old.md",), False, ()) not in log


def test_a_shadow_store_is_read_and_deleted_with_the_primary(steps: Steps, log: list[tuple[Any, ...]]) -> None:
    store, shadow = PlainStore(), PlainStore()
    store.setup(log, {"a.md": ROWS["a.md"][:1]})
    shadow.setup(log, {"a.md": ROWS["a.md"][1:], "b.md": ROWS["b.md"]}, table="chunks_shadow")

    result = _forget_memory_unlocked(store, ["a.md"], shadow_store=shadow)  # type: ignore[arg-type]  # arg-type: fakes of the store's shape

    assert log == [
        ("plan", ("a.md",), ("a.md",), False),
        ("texts", "chunks_main", ("a.md",)),
        ("texts", "chunks_shadow", ("a.md",)),
        ("delete_across", ("chunks_main", "chunks_shadow"), ("a.md",), False),
        ("staged", "acme", ("a.md",)),
        ("cache", A_DIGESTS),
        ("graph", ("a.md",)),
        ("memo_requests", ("a.md",)),
    ]
    assert result.chunks_removed == 1


def test_a_lite_forget_marks_the_file_forgotten_and_erases_its_rescue(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = LiteFake()
    store.setup(log, ROWS)
    store.lookups = [RescueRoots(usable=[Path("/rescue")], unreached=[])]

    result = _forget_memory_unlocked(store, ["a.md"])  # type: ignore[arg-type]  # arg-type: a fake lite store

    assert log == [
        ("plan", ("a.md",), ("a.md",), False),
        ("texts", "chunks_main", ("a.md",)),
        ("roots",),
        ("delete", ("a.md",), False, ("mark_forgotten",)),
        ("staged", "acme", ("a.md",)),
        ("cache", A_DIGESTS),
        ("roots",),
        ("rescue", (Path("/rescue"),), ("alpha one", "alpha two"), ("a.md",)),
        ("graph", ("a.md",)),
        ("memo_requests", ("a.md",)),
    ]
    assert set(store.rows) == {"b.md"}
    assert result.message == "Forgot 2 chunk(s) from 1 source(s)."


def test_a_lite_forget_with_nothing_to_delete_does_not_mark_or_look_up_roots(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = LiteFake()
    store.setup(log, ROWS)
    store.lookups = [RescueRoots(usable=[Path("/rescue")], unreached=[])]

    _forget_memory_unlocked(store, ["gone.md"])  # type: ignore[arg-type]  # arg-type: a fake lite store

    assert [entry[0] for entry in log] == ["plan", "staged", "cache", "graph", "memo_requests"]


def test_a_rescue_store_that_removed_no_chunk_skips_the_rescue_erasure(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = RescueFake()
    store.setup(log, {"empty.md": []})
    store.lookups = [RescueRoots(usable=[Path("/rescue")], unreached=[], unread=True)]

    result = _forget_memory_unlocked(store, ["empty.md"])  # type: ignore[arg-type]  # arg-type: a fake rescue store

    assert [entry[0] for entry in log] == ["plan", "texts", "roots", "delete", "staged", "cache", "graph", "memo_requests"]
    assert result.message == "Forgot 0 chunk(s) from 1 source(s)."


@pytest.mark.parametrize("named", [True, False], ids=["local", "server"])
def test_the_rescue_report_uses_the_roots_found_after_the_delete(
    steps: Steps, log: list[tuple[Any, ...]], named: bool
) -> None:
    store = RescueFake()
    store.setup(log, ROWS)
    store.lookups = [
        RescueRoots(usable=[Path("/r1"), Path("/r3")], unreached=["/gone"]),
        RescueRoots(usable=[Path("/r2"), Path("/r1")], unreached=["/r3", "/gone"], unread=True, unchecked=["$SETTING"]),
    ]
    store.rescue_outcome = (2, 1, ["/r2"])

    result = _forget_memory_unlocked(store, ["a.md"], name_rescue_roots=named)  # type: ignore[arg-type]  # arg-type: a fake rescue store

    assert ("rescue", (Path("/r1"), Path("/r2")), ("alpha one", "alpha two"), ("a.md",)) in log

    def where(names: str, count: int) -> str:
        return names if named else f"{count} root(s) the server log names"

    assert result.message == (
        "Forgot 2 chunk(s) from 1 source(s)."
        " Erased 2 atomic rescue view set(s) and removed 1 rescue artifact(s) built with the deleted text."
        f" WARNING: the chunk deletion succeeded but erasing them from the atomic rescue under "
        f"{where('/r2', 1)} failed. A view store or artifact folder there may still "
        "hold the deleted vectors, and a re-run finds no rows to erase them by. Wait for "
        "active rescue builds to finish and confirm artifact ownership before removing affected files."
        " WARNING: the record of where this tenant's atomic rescue was built could not be read, "
        "so it may still hold the deleted text's vectors in micro-views.sqlite and the generation "
        "folders under its root; delete them there, which costs only a rebuild."
        f" NOTE: an atomic rescue may have been built under {where('/gone, /r3', 2)}, which this process cannot reach. "
        "Erasure could not check for deleted vectors there, so they may remain. "
        "Verify the root and artifact ownership before removing any affected files."
        f" NOTE: this process cannot reach {where('$SETTING', 1)} for atomic rescue erasure. "
        "Erasure could not check for deleted vectors there, so they may remain. "
        "Verify the root and artifact ownership before removing any affected files."
    )


@pytest.mark.parametrize(
    ("error", "named_type"),
    [(AtomicRescueArtifactError("/host/path broke"), True), (OSError("/host/path broke"), False)],
    ids=["artifact-error", "other-error"],
)
def test_a_failed_rescue_erasure_is_reported_without_its_text(
    steps: Steps, log: list[tuple[Any, ...]], error: BaseException, named_type: bool
) -> None:
    store = RescueFake()
    store.setup(log, ROWS)
    store.lookups = [RescueRoots(usable=[Path("/r1")], unreached=[])]
    store.rescue_outcome = error

    result = _forget_memory_unlocked(store, ["a.md"])  # type: ignore[arg-type]  # arg-type: a fake rescue store

    expected = (
        "Forgot 2 chunk(s) from 1 source(s)."
        " WARNING: the chunk deletion succeeded but erasing them from the atomic rescue failed, "
        "so cleanup under RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT remains incomplete. "
        "Confirm artifact ownership before removing shared folders."
    )
    if named_type:
        expected += " The rescue raised AtomicRescueArtifactError; its message is in this host's log."
    assert result.message == expected
    assert [entry[0] for entry in log][-3:] == ["rescue", "graph", "memo_requests"]


def test_a_generation_forget_erases_the_text_its_delete_committed(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = GenerationFake()
    store.setup(log, ROWS)
    store.lookups = [RescueRoots(usable=[Path("/r1")], unreached=[])]
    store.late_text = ("built while waiting", {})

    result = _forget_memory_unlocked(store, ["a.md"])  # type: ignore[arg-type]  # arg-type: a fake generation store

    assert log == [
        ("plan", ("a.md",), ("a.md",), False),
        ("texts", "chunks_main", ("a.md",)),
        ("roots",),
        ("delete", ("a.md",), False, ("erased_texts",)),
        ("staged", "acme", ("a.md",)),
        ("cache", A_DIGESTS | {text_digest("built while waiting")}),
        ("roots",),
        (
            "rescue", (Path("/r1"),),
            ("alpha one", "alpha two", "alpha one", "alpha two", "built while waiting"), ("a.md",),
        ),
        ("graph", ("a.md",)),
        ("memo_requests", ("a.md",)),
    ]
    assert result.chunks_removed == 2


@pytest.mark.parametrize("cleanups_fail", [False, True], ids=["cleanups-run", "cleanups-fail"])
def test_a_generation_delete_that_fails_part_way_cleans_what_committed_and_raises(
    steps: Steps, log: list[tuple[Any, ...]], cleanups_fail: bool
) -> None:
    store = GenerationFake()
    store.setup(log, ROWS)
    store.lookups = [RescueRoots(usable=[Path("/r1")], unreached=[])]
    store.fail_after = 1
    if cleanups_fail:
        steps.cache = RuntimeError("cache")
        store.rescue_outcome = RuntimeError("rescue")
        steps.graph = GraphFailed([])

    with pytest.raises(RuntimeError, match="delete failed mid-way"):
        _forget_memory_unlocked(store, ["a.md", "b.md"], scrub_pending=steps.scrub_pending)  # type: ignore[arg-type]  # arg-type: a fake generation store

    assert log == [
        ("plan", ("a.md", "b.md"), ("a.md", "b.md"), False),
        ("texts", "chunks_main", ("a.md", "b.md")),
        ("roots",),
        ("delete", ("a.md", "b.md"), False, ("erased_texts",)),
        ("cache", A_DIGESTS),
        ("roots",),
        ("rescue", (Path("/r1"),), ("alpha one", "alpha two"), ("a.md", "b.md")),
        ("graph", ("a.md", "b.md")),
    ]
    assert set(store.rows) == {"b.md"}


def test_a_generation_delete_that_fails_before_any_commit_cleans_nothing(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = GenerationFake()
    store.setup(log, ROWS)
    store.lookups = [RescueRoots(usable=[], unreached=[])]
    store.fail_after = 0

    with pytest.raises(RuntimeError, match="delete failed mid-way"):
        _forget_memory_unlocked(store, ["a.md"])  # type: ignore[arg-type]  # arg-type: a fake generation store

    assert [entry[0] for entry in log] == ["plan", "texts", "roots", "delete"]


def test_assistant_memos_are_journaled_before_the_delete_and_their_requests_erased_after(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = PlainStore()
    store.setup(log, {"/m/x.memo.md": [("memo", {})]}, journals=("/m/earlier.memo.md",))

    _forget_memory_unlocked(store, ["/m/x.memo.md", "/m/earlier.memo.md"])  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert log == [
        ("plan", ("/m/x.memo.md", "/m/earlier.memo.md"), ("/m/x.memo.md",), False),
        ("texts", "chunks_main", ("/m/x.memo.md",)),
        ("journal", "forget_memo_journal", "/m/x.memo.md", ()),
        ("delete", ("/m/x.memo.md",), False, ()),
        ("staged", "acme", ("/m/x.memo.md",)),
        ("cache", frozenset({text_digest("memo")})),
        ("graph", ("/m/earlier.memo.md", "/m/x.memo.md")),
        ("memo_requests", ("/m/earlier.memo.md", "/m/x.memo.md")),
    ]


def test_a_caller_that_erases_memo_requests_itself_gets_no_journal_step(
    steps: Steps, log: list[tuple[Any, ...]]
) -> None:
    store = PlainStore()
    store.setup(log, {"/m/x.memo.md": [("memo", {})]})

    _forget_memory_unlocked(store, ["/m/x.memo.md"], erase_memo_requests=False)  # type: ignore[arg-type]  # arg-type: a fake of the store's shape

    assert [entry[0] for entry in log] == ["plan", "texts", "delete", "staged", "cache", "graph"]
