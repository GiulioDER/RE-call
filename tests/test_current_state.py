import contextlib
from datetime import UTC, datetime

import pytest

from recall.current_state import project_current_state
from recall.lineage import store_generation_id
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.store import resolve_supersession_candidates
from recall.types import Chunk
from recall.memory_lifecycle import current_state_memory


NOW = datetime(2026, 8, 24, tzinfo=UTC)


class Store:
    tenant = "tenant-a"
    generation_id = "gen-1"

    def __init__(self, chunks, candidates=(), unresolved=frozenset()):
        self._chunks = chunks
        self._candidates = dict(candidates)
        # Parameterised because every fake store in this suite used to hardcode an empty set,
        # which made `unresolved_supersession_reference` unreachable by construction. See the
        # two tests at the end of this file.
        self._unresolved = frozenset(unresolved)

    def iter_chunks(self, batch_size=1000):
        del batch_size
        return iter(self._chunks)

    def supersession_all(self):
        return {}, self._unresolved, self._candidates


def test_current_state_is_deterministic_and_generation_bound() -> None:
    store = Store(
        [
            Chunk("a", "a.md", "old", {"file": "a.md"}),
            Chunk("b", "b.md", "new", {"file": "b.md"}),
        ],
        {"a.md": [("b.md", NOW)]},
    )
    first = project_current_state(store, as_of=NOW)
    second = project_current_state(store, as_of=NOW)
    assert first == second
    assert first.generation_id == "gen-1"
    states = {record.source: record.state for record in first.records}
    assert states == {"a.md": "superseded", "b.md": "current"}


def test_current_state_does_not_expose_denied_source_membership() -> None:
    """At 65b7a791c the two empty responses exposed different projection IDs."""
    policy = SourceSecurityPolicy((SourceRule("public"),))
    store = Store([
        Chunk("visible", "public/note.md", "visible", {"file": "public/note.md"}),
        Chunk("hidden", "private/note.md", "hidden", {"file": "private/note.md"}),
    ])
    options = {"as_of": NOW, "security_policy": policy, "access_context": AccessContext("reader", store.tenant)}
    denied = current_state_memory(store, source="private/note.md", **options)
    missing = current_state_memory(store, source="missing.md", **options)
    assert denied.records == missing.records == []
    assert denied.projection_id == missing.projection_id
    listed = current_state_memory(store, max_records=1, **options)
    assert [record.source for record in listed.records] == ["public/note.md"]


def test_current_state_fails_closed_on_multiple_live_successors() -> None:
    store = Store(
        [Chunk("a", "a.md", "old", {"file": "a.md"})],
        {"a.md": [("b.md", NOW), ("c.md", NOW)]},
    )
    record = project_current_state(store, as_of=NOW).records[0]
    assert record.state == "ambiguous"
    assert "multiple_live_successors" in record.diagnostics


def test_current_state_reports_validity_window_states() -> None:
    store = Store(
        [
            Chunk("future", "future.md", "future", {"file": "future.md", "valid_from": "2027-01-01"}),
            Chunk("past", "past.md", "past", {"file": "past.md", "valid_until": "2026-01-01"}),
        ]
    )
    states = {record.source: record.state for record in project_current_state(store, as_of=NOW).records}
    assert states == {"future.md": "not_yet_valid", "past.md": "expired"}


def test_current_state_fails_closed_on_malformed_supersession_metadata() -> None:
    store = Store([Chunk("bad", "bad.md", "bad", {"file": "bad.md", "supersedes": 7})])
    record = project_current_state(store, as_of=NOW).records[0]
    assert record.state == "invalid"
    assert "malformed_supersession_metadata" in record.diagnostics


def test_current_state_serving_bound_fails_closed_before_assembling_more_records() -> None:
    store = Store(
        [
            Chunk("a", "a.md", "a", {"file": "a.md"}),
            Chunk("b", "b.md", "b", {"file": "b.md"}),
        ]
    )
    with pytest.raises(ValueError, match="exceeds max_records"):
        project_current_state(store, as_of=NOW, max_records=1)


def test_current_state_refuses_an_oversized_projection_before_the_supersession_scan() -> None:
    """The bound is decided from the grouped sources, before any per-source work.

    `max_records` refuses (it never trims), and which sources it counts is fixed once the rows
    are grouped. Checking it only inside the final loop paid for `supersession_all`, a record per
    source and the whole dependency build first, and then refused anyway.

    Red proof (2026-09-23, base ``c7f2b9bc``), node
    ``tests/test_current_state.py::test_current_state_refuses_an_oversized_projection_before_the_supersession_scan``:
    against the unchanged ``recall.current_state._project`` the tripwire fires, ``AssertionError:
    the supersession scan ran before the bound was checked``, instead of the ValueError.
    """

    class _Tripwire(Store):
        def supersession_all(self):
            raise AssertionError("the supersession scan ran before the bound was checked")

    store = _Tripwire(
        [
            Chunk("a", "a.md", "a", {"file": "a.md"}),
            Chunk("b", "b.md", "b", {"file": "b.md"}),
        ]
    )
    with pytest.raises(ValueError, match="exceeds max_records"):
        project_current_state(store, as_of=NOW, max_records=1)
    # A source filter counts only what it matches, exactly as the final loop does.
    with pytest.raises(AssertionError, match="supersession scan"):
        project_current_state(store, as_of=NOW, source="a.md", max_records=1)


def test_current_state_rejects_an_unbounded_serving_limit() -> None:
    with pytest.raises(ValueError, match="<= 1000"):
        project_current_state(Store([]), as_of=NOW, max_records=1001)


def test_dependency_invalidation_never_masks_a_fail_closed_state() -> None:
    """A fail-closed verdict outranks `dependency_invalidated`, and the diagnostic still fires.

    `ambiguous` and `invalid` mean "this projection cannot be trusted about this source at all".
    Replacing either with `dependency_invalidated` swaps an admission of ignorance for a
    confident, specific explanation the reader will act on, and it silently defeats the two
    guarantees the neighbouring `fails_closed` tests exist to hold.

    The store below declares NO dependencies. The invalidation reason arrives anyway, naming the
    source as its own dependency because its base state is bad, which is precisely the case where
    relabelling is least informative.
    """
    store = Store(
        [Chunk("a", "a.md", "old", {"file": "a.md"})],
        {"a.md": [("b.md", NOW), ("c.md", NOW)]},
    )
    record = project_current_state(store, as_of=NOW).records[0]

    assert record.state == "ambiguous"
    # Narrowing the relabel must not lose the finding: it is still reported as a diagnostic, so
    # both facts survive and the more actionable one is the state.
    assert "dependency_invalidated" in record.diagnostics


def test_a_current_document_is_still_relabelled_when_a_dependency_fails() -> None:
    """The narrowing must not disable the feature: `current` is the state it exists to change.

    Without this, narrowing the relabel to `current` could be satisfied by never relabelling
    anything, and the suite would stay green while the feature did nothing.
    """
    store = Store(
        [
            Chunk("p", "prereq.md", "old", {"file": "prereq.md", "valid_until": "2026-08-01"}),
            Chunk(
                "d",
                "dependent.md",
                "text",
                {"file": "dependent.md", "recall_graph": {"depends_on": ["prereq.md"]}},
            ),
        ],
    )
    states = {r.source: r.state for r in project_current_state(store, as_of=NOW).records}

    assert states["prereq.md"] == "expired"
    assert states["dependent.md"] == "dependency_invalidated"


def test_current_state_flags_a_source_named_in_the_unresolved_set() -> None:
    """Arm one of the `unresolved_supersession_reference` guard, driven by the REAL producer.

    `resolve_supersession_candidates` is thoroughly tested and `_record`'s consumption of its
    `unresolved` output was not, which left the seam between them unwatched: every fake store in
    this suite returned `frozenset()`, so the branch was unreachable by construction rather than
    by oversight.

    The rows below are the shape that actually produces a non-empty set: two indexed files share
    the stem `a`, so a `supersedes: a.md` claim cannot be resolved to one of them without
    guessing, and both candidates are named. Neither candidate carries `supersedes` metadata of
    its own, so only `source in unresolved` can be responsible for the diagnostic.

    Fail direction, and why this is worth a test: with the guard gone these fall through to
    `current`, so a document something claims to supersede is served as current with nothing
    attached saying the lineage link is broken.
    """
    rows = [("dir1/a.md", None, NOW), ("dir2/a.md", None, NOW), ("c.md", "a.md", NOW)]
    _edges, unresolved, candidates = resolve_supersession_candidates(rows)
    assert unresolved == frozenset({"dir1/a.md", "dir2/a.md"})

    store = Store(
        [
            Chunk("1", "dir1/a.md", "one", {"file": "dir1/a.md"}),
            Chunk("2", "dir2/a.md", "two", {"file": "dir2/a.md"}),
            Chunk("3", "c.md", "claimant", {"file": "c.md", "supersedes": "a.md"}),
        ],
        candidates,
        unresolved,
    )
    records = {record.source: record for record in project_current_state(store, as_of=NOW).records}

    for source in ("dir1/a.md", "dir2/a.md"):
        assert records[source].state == "ambiguous"
        assert "unresolved_supersession_reference" in records[source].diagnostics


def test_current_state_flags_a_chunk_whose_supersedes_target_is_unresolved() -> None:
    """Arm two: the chunk's own `supersedes:` value is the thing that could not be resolved.

    The source is deliberately absent from `unresolved`, so arm one cannot fire and the
    diagnostic can only come from the `any(...)` over this source's chunks. Injected directly
    rather than produced, because the two arms compare different domains: `unresolved` holds
    root-relative file identifiers while the arm-two key is a STEM (`supersedes_key` strips the
    directory and the `.md`). They coincide only for a corpus holding an extensionless file whose
    name equals another file's stem, which is what `"a"` below stands for.
    """
    store = Store(
        [Chunk("c", "c.md", "claimant", {"file": "c.md", "supersedes": "a"})],
        (),
        frozenset({"a"}),
    )
    record = project_current_state(store, as_of=NOW).records[0]

    assert record.source == "c.md"
    assert record.state == "ambiguous"
    assert "unresolved_supersession_reference" in record.diagnostics


def test_current_state_reads_the_corpus_without_its_text() -> None:
    """The projection never reads chunk text, so it asks the store to leave the text out.

    Red proof (2026-09-23, against ``recall/current_state.py`` at ``b4ea62ab``, whose reader call is
    master's), node
    ``tests/test_current_state.py::test_current_state_reads_the_corpus_without_its_text``: the
    unchanged ``recall.current_state._project`` calls the public ``iter_chunks_with_times``, whose
    tripwire here raises ``AssertionError: the text-bearing reader was used``.
    """
    chunks = [
        Chunk("a", "a.md", "old", {"file": "a.md"}),
        Chunk("b", "b.md", "new", {"file": "b.md"}),
    ]
    candidates = {"a.md": [("b.md", NOW)]}

    class _TimedStore(Store):
        def __init__(self, text: bool) -> None:
            super().__init__(
                chunks if text else [Chunk(c.id, c.source, "", c.metadata) for c in chunks],
                candidates,
            )
            self.include_text: list[bool] = []

        def _iter_chunks_with_times(self, batch_size, *, include_text):
            del batch_size
            self.include_text.append(include_text)
            return ((chunk, NOW) for chunk in self._chunks)

        def iter_chunks_with_times(self, batch_size=1000):
            raise AssertionError("the text-bearing reader was used")

    textless = _TimedStore(text=False)
    projection = project_current_state(textless, as_of=NOW)

    assert textless.include_text == [False]
    # The same projection as from rows that carry their text: text never mattered to it.
    with_text = Store(chunks, candidates)
    with_text.iter_chunks_with_times = lambda batch_size=1000: ((c, NOW) for c in chunks)
    assert projection == project_current_state(with_text, as_of=NOW)


def test_lite_projection_reports_a_chunk_first_indexed_after_known_as_of(tmp_path) -> None:
    """A LiteStore dates each record by its `first_indexed_at`, so a replay before it is not yet known.

    red_proofs.toml#current-state-lite-transaction-time
    """
    from datetime import timedelta

    from recall.lite.store import LiteStore

    store = LiteStore(tmp_path / "memory.db", dim=2, tenant="tenant-a")
    try:
        store.upsert([Chunk("a", "a.md", "text", {"file": "a.md"})], [[1.0, 0.0]])
        indexed = datetime.now(UTC)
        before = project_current_state(store, as_of=indexed, known_as_of=indexed - timedelta(days=30))
        after = project_current_state(store, as_of=indexed, known_as_of=indexed + timedelta(days=1))
    finally:
        store.close()

    assert [(record.source, record.state) for record in before.records] == [("a.md", "not_yet_known")]
    assert [(record.source, record.state) for record in after.records] == [("a.md", "current")]


def test_lite_projection_refuses_a_malformed_first_indexed_at_under_known_as_of(tmp_path) -> None:
    """A `first_indexed_at` that does not parse is refused by the replay and by the timed chunk reader itself.

    The replay alone would not show the reader refuses it: the supersession read parses the same column.

    red_proofs.toml#current-state-lite-transaction-time
    """
    import sqlite3
    from datetime import timedelta

    from recall.lite.store import LiteStore

    path = tmp_path / "memory.db"
    store = LiteStore(path, dim=2, tenant="tenant-a")
    try:
        store.upsert([Chunk("a", "a.md", "text", {"file": "a.md"})], [[1.0, 0.0]])
        indexed = datetime.now(UTC)
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE chunks SET first_indexed_at = 'not-a-time' WHERE id = 'a'")
        projected = None
        try:
            project_current_state(store, as_of=indexed, known_as_of=indexed + timedelta(days=1))
        except ValueError as exc:
            projected = exc
        read = None
        try:
            list(store._iter_chunks_with_times(1000, include_text=False))
        except ValueError as exc:
            read = exc
    finally:
        store.close()

    assert projected is not None, "a malformed first_indexed_at was projected"
    assert "not-a-time" in str(projected)
    assert read is not None, "the timed chunk reader accepted a malformed first_indexed_at"
    assert "not-a-time" in str(read)


def test_current_state_refuses_known_as_of_on_a_store_without_assertion_times() -> None:
    """A store that cannot date its chunks cannot answer a transaction time replay, so it is refused.

    red_proofs.toml#current-state-untimed-store-refuses-known-as-of
    """
    store = Store([Chunk("a", "a.md", "text", {"file": "a.md"})])

    raised = None
    try:
        project_current_state(store, as_of=NOW, known_as_of=NOW)
    except ValueError as exc:
        raised = exc
    assert raised is not None, "an untimed store answered a known_as_of replay"
    assert "known_as_of" in str(raised)
    # Without a transaction time instant the untimed read still serves.
    assert [record.state for record in project_current_state(store, as_of=NOW).records] == ["current"]


def test_current_state_hashes_each_served_record_once(monkeypatch) -> None:
    """For three sources, `recall.current_state` hashes three record ids and the projection's id, once each.

    red_proofs.toml#current-state-hashes-each-record-once
    """
    import recall.current_state as current_state

    hashed = []
    digest = current_state.canonical_sha256

    def counted(payload):
        hashed.append(payload)
        return digest(payload)

    monkeypatch.setattr(current_state, "canonical_sha256", counted)
    store = Store([Chunk(name, f"{name}.md", name, {"file": f"{name}.md"}) for name in "abc"])

    projection = project_current_state(store, as_of=NOW)

    assert len(projection.records) == 3
    assert len(hashed) == 4


def test_current_state_hands_the_dependency_build_a_utc_known_as_of(monkeypatch) -> None:
    """`known_as_of` is normalised once at the boundary, so every consumer receives the same UTC instant.

    red_proofs.toml#current-state-normalises-known-as-of-once
    """
    from datetime import timedelta, timezone

    from recall import authored_projection

    received = []
    build = authored_projection.build_dependency_projection

    def recorded(*args, **kwargs):
        received.append(kwargs["known_as_of"])
        return build(*args, **kwargs)

    monkeypatch.setattr(authored_projection, "build_dependency_projection", recorded)
    store = Store([])
    store.iter_chunks_with_times = lambda: iter([(Chunk("a", "a.md", "text", {"file": "a.md"}), NOW)])
    known = NOW.astimezone(timezone(timedelta(hours=2)))

    projection = project_current_state(store, as_of=NOW, known_as_of=known)

    assert received == [NOW]
    assert received[0].utcoffset() == timedelta(0)
    assert projection.known_as_of == NOW


def test_current_state_keys_its_records_by_the_dependency_projections_file_rule(monkeypatch) -> None:
    """Records and dependency nodes are joined by file name, so one rule must name both.

    red_proofs.toml#current-state-names-files-by-the-dependency-rule
    """
    import recall.current_state as current_state
    import recall.dependency_invalidation as dependency_invalidation
    from recall import authored_projection

    owner_rule = dependency_invalidation.source_file

    def prefixed(chunk):
        return "corpus/" + owner_rule(chunk)

    monkeypatch.setattr(dependency_invalidation, "source_file", prefixed)
    monkeypatch.setattr(current_state, "source_file", prefixed)
    monkeypatch.setattr(authored_projection, "source_file", prefixed)
    prerequisite = {"file": "prereq.md", "valid_until": "2026-08-01"}
    dependent = {"file": "dependent.md", "recall_graph": {"depends_on": ["corpus/prereq.md"]}}
    store = Store(
        [Chunk("p", "prereq.md", "old", prerequisite), Chunk("d", "dependent.md", "text", dependent)]
    )

    states = {r.source: r.state for r in project_current_state(store, as_of=NOW).records}

    assert states == {
        "corpus/prereq.md": "expired",
        "corpus/dependent.md": "dependency_invalidated",
    }


def _dependency_store():
    """Three sources: one superseded, one expired prerequisite and its dependent."""
    return Store(
        [
            Chunk("a", "a.md", "old", {"file": "a.md"}),
            Chunk("b", "b.md", "new", {"file": "b.md"}),
            Chunk("p", "prereq.md", "old", {"file": "prereq.md", "valid_until": "2026-08-01"}),
            Chunk(
                "d",
                "dependent.md",
                "text",
                {"file": "dependent.md", "recall_graph": {"depends_on": ["prereq.md", "a.md"]}},
            ),
        ],
        {"a.md": [("b.md", NOW)]},
    )


class _ReadyMarkerStore(Store):
    """A store whose persisted dependency marker is ready and holds no edge or diagnostic rows."""

    _tenant = "tenant-a"

    def _with_retry(self, operation):
        del operation
        return {"dependency_projection": {"ready": True}}, (), ()


def test_the_trust_path_reads_dependencies_without_building_served_records(monkeypatch) -> None:
    """Both trust path readers of the dependency projection build no per source served record.

    red_proofs.toml#dependency-projection-skips-records-store
    red_proofs.toml#dependency-projection-skips-records-trust
    """
    import recall.current_state as current_state
    from recall.store_supersession import SupersessionMixin
    from recall.trust import _read_dependency_projection

    built = []
    projected_record = current_state._projected_record

    def counted(*args, **kwargs):
        built.append(args[0].source)
        return projected_record(*args, **kwargs)

    monkeypatch.setattr(current_state, "_projected_record", counted)

    def refusal(code):
        raise AssertionError(f"refused with {code}")

    through_trust, fault = _read_dependency_projection(
        Store([Chunk("a", "a.md", "text", {"file": "a.md"})]), NOW, None, False, refusal
    )
    through_store = SupersessionMixin.dependency_projection(
        _ReadyMarkerStore([Chunk("a", "a.md", "text", {"file": "a.md"})]), as_of=NOW
    )

    assert fault is None
    assert through_trust is not None
    assert through_store is not None
    assert built == []


@pytest.mark.parametrize("known_as_of", [None, NOW])
def test_the_dependency_projection_entry_matches_the_full_projection(known_as_of) -> None:
    """Control, not a red to green test: it passes before and after the split it guards.

    `project_dependency_state` reads the same rows into the same graph as `project_current_state`,
    so its dependency projection is the one the full projection carries.
    """
    from recall.current_state import project_dependency_state

    store = _dependency_store()
    store.iter_chunks_with_times = lambda: ((chunk, NOW) for chunk in store._chunks)

    full = project_current_state(store, as_of=NOW, known_as_of=known_as_of)
    alone = project_dependency_state(store, as_of=NOW, known_as_of=known_as_of)

    assert full.dependency_projection is not None
    assert full.dependency_projection.invalidations
    assert alone == full.dependency_projection


class _UnnamedGenerationStore(Store):
    """A store whose `generation_id` attribute exists but holds None."""

    generation_id = None


class _BoundGenerationStore(Store):
    """A store whose generation binding names a generation its bare attribute does not."""

    def generation_binding(self):
        return {"generation_id": "gen-bound"}


class _UnnamedSnapshotStore(_BoundGenerationStore):
    """A bound store whose snapshot yields None, as `LiteStore.snapshot` does."""

    @contextlib.contextmanager
    def snapshot(self):
        yield None


@pytest.mark.parametrize(("store_class", "expected"), [
    (_UnnamedGenerationStore, "legacy"),
    (_BoundGenerationStore, "gen-bound"),
    (_UnnamedSnapshotStore, "gen-bound"),
])
def test_current_state_names_the_generation_as_records_does(store_class, expected) -> None:
    """red_proofs.toml#current-state-generation-id-rule and
    red_proofs.toml#current-state-snapshot-generation-id-rule"""
    store = store_class([Chunk("a", "a.md", "text", {"file": "a.md"})])
    projection = project_current_state(store, as_of=NOW)
    assert projection.generation_id == store_generation_id(store) == expected


def _only_record(*chunks, **options):
    (record,) = project_current_state(Store(list(chunks)), as_of=NOW, **options).records
    return record


def _memo_chunk(name: str, **window) -> Chunk:
    return Chunk(name, "a.md", name, {"file": "a.md", **window})


@pytest.mark.parametrize("changed", [
    [_memo_chunk("a", valid_until="2028-01-31")],
    [_memo_chunk("a", valid_until="2027-01-31", valid_from="2026-01-01")],
    [_memo_chunk("b", valid_until="2027-01-31")],
    [_memo_chunk("a", valid_until="2027-01-31"), _memo_chunk("b", valid_until="2027-01-31")],
], ids=["valid-until", "valid-from", "other-chunk", "one-more-chunk"])
def test_a_state_id_changes_with_the_served_content(changed) -> None:
    """red_proofs.toml#current-state-id-covers-the-served-record"""
    record, other = _only_record(_memo_chunk("a", valid_until="2027-01-31")), _only_record(*changed)
    assert record.state == other.state == "current"
    assert record.state_id != other.state_id
    assert other.state_id == _only_record(*changed).state_id, "the same content has one id"


def test_a_state_id_changes_with_the_successor_and_the_diagnostics() -> None:
    """red_proofs.toml#current-state-id-covers-the-served-record"""
    old = Chunk("a", "a.md", "old", {"file": "a.md"})

    def record(candidates=(), **metadata):
        chunk = Chunk("a", "a.md", "old", {**old.metadata, **metadata})
        return project_current_state(Store([chunk], candidates), as_of=NOW).records[0]

    by_b, by_c = record({"a.md": [("b.md", NOW)]}), record({"a.md": [("c.md", NOW)]})
    assert by_b.state == by_c.state == "superseded"
    assert by_b.state_id != by_c.state_id
    bad_edge, bad_window = record(supersedes={"bad": "shape"}), record(valid_until="soon")
    assert bad_edge.state == bad_window.state == "invalid"
    assert bad_edge.diagnostics != bad_window.diagnostics
    assert bad_edge.state_id != bad_window.state_id


def test_a_state_id_names_the_transaction_time_it_was_read_at() -> None:
    """red_proofs.toml#current-state-id-names-its-transaction-time"""
    class TimedStore(Store):
        def iter_chunks_with_times(self):
            return ((chunk, NOW) for chunk in self._chunks)

    store = TimedStore([_memo_chunk("a")])
    live = project_current_state(store, as_of=NOW).records[0]
    replayed = project_current_state(store, as_of=NOW, known_as_of=NOW).records[0]
    assert live.state == replayed.state == "current"
    assert live.state_id != replayed.state_id


@pytest.mark.parametrize("reverse", [False, True], ids=["open-first", "dated-first"])
@pytest.mark.parametrize("window", [{"valid_until": "2026-06-30"}, {"valid_from": "2027-03-01"}], ids=["end", "start"])
def test_an_open_validity_side_of_one_chunk_leaves_the_source_open(window, reverse) -> None:
    """red_proofs.toml#current-state-open-validity-end-wins and
    red_proofs.toml#current-state-open-validity-start-wins."""
    chunks = [_memo_chunk("a"), _memo_chunk("b", **window)]
    record = _only_record(*(reversed(chunks) if reverse else chunks))
    assert (record.state, record.valid_from, record.valid_until) == ("current", None, None)


def test_dated_validity_sides_still_span_the_widest_window() -> None:
    """A control, exempt from the ledger: two dated chunks read as they did before an open side won."""
    record = _only_record(
        _memo_chunk("a", valid_from="2026-01-01", valid_until="2026-06-30"),
        _memo_chunk("b", valid_from="2026-03-01", valid_until="2026-12-31"),
    )
    assert record.state == "current"
    assert record.valid_from == datetime(2026, 1, 1, tzinfo=UTC)
    assert record.valid_until is not None and record.valid_until.date() == datetime(2026, 12, 31, tzinfo=UTC).date()
