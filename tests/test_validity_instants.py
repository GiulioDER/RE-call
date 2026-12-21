"""Validity dates that carry an instant: one reader, offsets honoured, bare dates unchanged.

A writer that holds an instant (a Jira issue's creation time) had to cut it to a calendar day, and
RE-call read every day as UTC: a decision recorded at 00:30 on 5 December in +01:00 was "not yet
valid" until 00:00 UTC, so it did not supersede its predecessor for that hour (observed
2026-12-04). `recall.frontmatter.parse_bound` now reads a date-time with its offset as that
instant, keeps a bare date a UTC day, and refuses a date-time without an offset. Each test names
its row in `tests/red_proofs.toml`.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from recall.embeddings import HashingEmbedder
from recall.errors import RecallError
from recall.frontmatter import parse_bound, validity_bounds
from recall.index import Indexer
from recall.lint import lint_corpus
from recall.lite import LiteStore
from recall.lite.assistant_memos import ASSISTANT_AUTHOR, MemoFolder
from recall.lite.graph import load_graph
from recall.lite.memo_requests import write_memo
from recall.reasoning_graph import build_reasoning_graph
from recall.reasoning_planner import _lineage
from recall.index_graph._model import _relation_temporal_fields
from recall.supersession import store_supersession_graph
from recall.types import Chunk
from recall.application.graph_expansion import temporal_bounds
from tests.conftest import dev_search

DIM = 64
QUERY = "fx quote cache lifetime"


def _memo(folder: Path, name: str, **front: str) -> None:
    head = "".join(f"{key}: {value}\n" for key, value in front.items())
    (folder / name).write_text(f"---\n{head}---\n# {name}\n\n{QUERY}.\n", encoding="utf-8")


def _indexed(tmp_path: Path, memos: dict[str, dict[str, str]]) -> LiteStore:
    """The memos as files, indexed the way an application's tenant is: files, then `Indexer`."""
    folder = tmp_path / "memos"
    folder.mkdir()
    for name, front in memos.items():
        _memo(folder, name, **front)
    store = LiteStore(tmp_path / "m.db", dim=DIM)
    Indexer(store, HashingEmbedder(dim=DIM), env={}).index_path(folder)
    return store


def _chunks(tmp_path: Path, chunks: dict[str, dict[str, str]]) -> LiteStore:
    """Chunks written straight to the store, past the indexer's own refusal of bad dates."""
    rows = [Chunk(id=f"/c/{n}", source=f"/c/{n}", text=QUERY, metadata={"file": n, "ord": 0, **m})
            for n, m in chunks.items()]
    store = LiteStore(tmp_path / "m.db", dim=DIM)
    store.upsert(rows, HashingEmbedder(dim=DIM).embed([c.text for c in rows]))
    return store


def _successors(store: Any, file: str, at: datetime) -> tuple[str, ...]:
    """What an application asks for a decision's status: the graph walk at valid time `at`."""
    graph = store_supersession_graph(store)
    return tuple(Path(step).name for step in graph.successor_path(graph.key(file), now=at))


def _verdict(store: Any, file: str, at: datetime) -> tuple[str, str | None]:
    """The trust gate's verdict for `file` at `at`: what search shows on the panel."""
    result = dev_search(store, HashingEmbedder(dim=DIM), QUERY, k=20, now=at)
    hit = next(h for h in result.hits if Path(str(h.provenance.file)).name == file)
    successor = hit.validity.superseded_by
    return hit.verdict, Path(successor).name if successor else None


def _refusal(read: Any, *args: Any) -> str:
    """The ValueError `read` refuses `args` with, or "accepted": a plain value, so a reader that
    accepts fails the test's own assertion."""
    try:
        read(*args)
    except ValueError as exc:
        return str(exc)
    return "accepted"


MINUTE = timedelta(minutes=1)


@pytest.mark.parametrize(
    "created",
    [
        "2026-12-05T00:30:00.000+0100",  # as Jira writes it: 23:30 UTC on 4 December
        "2026-12-05T08:00:00+11:00",  # Sydney summer morning: 21:00 UTC the day before
        "2026-12-04T20:00:00-08:00",  # Pacific evening: 04:00 UTC the day after
    ],
    ids=["plus-01", "plus-11", "minus-08"],
)
def test_a_decision_superseded_as_it_is_recorded_hides_its_target_at_once(
    tmp_path: Path, created: str
) -> None:
    """Invariant: a successor whose `valid_from` is the instant it was recorded hides its target
    from that instant, not from the next UTC midnight, and not before it was recorded either, in a
    zone ahead of UTC and in one behind it. Row `red_proofs.toml#validity-instant-cut-to-its-day`."""
    store = _indexed(tmp_path, {
        "PAY-25.md": {"valid_from": "2026-11-20"},
        "PAY-49.md": {"valid_from": created, "supersedes": "[PAY-25.md]"},
    })
    recorded = datetime.fromisoformat(created).astimezone(UTC)
    with closing(store):
        assert _successors(store, "PAY-25.md", recorded + MINUTE) == ("PAY-49.md",)
        assert _verdict(store, "PAY-25.md", recorded + MINUTE) == ("superseded", "PAY-49.md")
        assert _verdict(store, "PAY-49.md", recorded + MINUTE) == ("ok", None)
        assert _successors(store, "PAY-25.md", recorded - MINUTE) == ()
        assert _verdict(store, "PAY-25.md", recorded - MINUTE) == ("ok", None)


@pytest.mark.parametrize(
    ("created", "before", "after"),
    [
        # Rome springs forward at 01:00 UTC on 29 March 2026: 03:30+02:00 is 01:30 UTC.
        ("2026-03-29T03:30:00+02:00", datetime(2026, 3, 29, 1, 20, tzinfo=UTC),
         datetime(2026, 3, 29, 1, 40, tzinfo=UTC)),
        # Rome falls back at 01:00 UTC on 25 October 2026: 02:15+01:00 is 01:15 UTC, an hour
        # after the wall clock first showed 02:15 (+02:00).
        ("2026-10-25T02:15:00+01:00", datetime(2026, 10, 25, 1, 10, tzinfo=UTC),
         datetime(2026, 10, 25, 1, 20, tzinfo=UTC)),
    ],
    ids=["spring-forward", "fall-back"],
)
def test_an_offset_across_a_dst_change_is_the_instant_it_names(
    tmp_path: Path, created: str, before: datetime, after: datetime
) -> None:
    """Invariant: the offset written with a date-time decides the instant, on both sides of a
    daylight saving change, never the wall clock alone.
    Row `red_proofs.toml#validity-instant-offset-ignored`."""
    store = _chunks(tmp_path, {"a.md": {}, "b.md": {"supersedes": "a.md", "valid_from": created}})
    with closing(store):
        assert _verdict(store, "a.md", before) == ("ok", None)
        assert _verdict(store, "a.md", after) == ("superseded", "b.md")


def test_a_bare_date_keeps_its_utc_day(tmp_path: Path) -> None:
    """Invariant: a corpus of bare dates means what it meant before (Validity Frontmatter 1.0,
    5.1 and 5.2): `valid_from` from 00:00 UTC, `valid_until` through 23:59:59.999999 UTC.
    Row `red_proofs.toml#validity-bare-until-loses-its-day`."""
    assert validity_bounds({"valid_from": "2026-12-05", "valid_until": "2026-12-06"}) == (
        datetime(2026, 12, 5, tzinfo=UTC),
        datetime(2026, 12, 6, 23, 59, 59, 999999, tzinfo=UTC),
    )
    store = _chunks(tmp_path, {"d.md": {"valid_from": "2026-12-05", "valid_until": "2026-12-06"}})
    with closing(store):
        assert _verdict(store, "d.md", datetime(2026, 12, 4, 23, 59, 59, tzinfo=UTC))[0] == "not_yet_valid"
        assert _verdict(store, "d.md", datetime(2026, 12, 5, tzinfo=UTC))[0] == "ok"
        assert _verdict(store, "d.md", datetime(2026, 12, 6, 23, 59, 59, tzinfo=UTC))[0] == "ok"
        assert _verdict(store, "d.md", datetime(2026, 12, 7, tzinfo=UTC))[0] == "expired"


def test_a_valid_until_instant_ends_at_that_instant(tmp_path: Path) -> None:
    """Invariant: `valid_until` as a date-time is that instant, inclusive, not the end of its
    day: the end of 30 September in +13:00 is 10:59:59 UTC.
    Row `red_proofs.toml#validity-instant-until-runs-to-day-end`."""
    end = "2026-09-30T23:59:59+13:00"
    assert parse_bound(end, "valid_until", end_of_day=True) == datetime(2026, 9, 30, 10, 59, 59, tzinfo=UTC)
    store = _chunks(tmp_path, {"t.md": {"valid_until": end}})
    with closing(store):
        assert _verdict(store, "t.md", datetime(2026, 9, 30, 10, 59, 59, tzinfo=UTC))[0] == "ok"
        assert _verdict(store, "t.md", datetime(2026, 9, 30, 11, tzinfo=UTC))[0] == "expired"


def test_a_date_time_without_an_offset_is_refused_everywhere(tmp_path: Path) -> None:
    """Invariant: a date-time with no offset names no instant, so lint reports it, the indexer
    refuses the memo, the trust gate verdicts it `invalid_metadata`, and `recall_remember`
    refuses it, rather than reading it as UTC.
    Row `red_proofs.toml#validity-naive-date-time-read-as-utc`."""
    folder = tmp_path / "memos"
    folder.mkdir()
    _memo(folder, "n.md", valid_from="2026-12-05T00:30")
    assert [i.code for i in lint_corpus(folder)].count("invalid-date") == 1
    with closing(LiteStore(tmp_path / "i.db", dim=DIM)) as store:
        assert "offset" in _refusal(Indexer(store, HashingEmbedder(dim=DIM), env={}).index_path, folder)
    with closing(_chunks(tmp_path, {"n.md": {"valid_from": "2026-12-05T00:30"}})) as store:
        assert _verdict(store, "n.md", datetime(2026, 12, 6, tzinfo=UTC))[0] == "invalid_metadata"
    refused = MemoFolder(tmp_path / "assistant").write("FX quotes cache for 5 s.", valid_from="2026-12-05T00:30")
    assert "offset" in refused["refused"]


def test_recall_remember_keeps_the_instant_it_is_given(tmp_path: Path) -> None:
    """Invariant: `recall_remember` takes what the reader takes, so the assistant can record
    "from now" in the user's zone as an instant.
    Row `red_proofs.toml#remember-refuses-a-date-time`."""
    folder = MemoFolder(tmp_path / "assistant")
    written = folder.write("FX quotes cache for 5 s.", valid_from="2026-12-05T00:30:00+01:00")
    assert "refused" not in written, written
    text = (folder.folder / f"{written['memo_id']}.md").read_text(encoding="utf-8")
    assert "valid_from: 2026-12-05T00:30:00+01:00\n" in text


def test_relations_and_graph_expansion_read_dates_as_the_front_matter_does() -> None:
    """Invariant: the reasoning graph's relation times and the graph expansion's neighbour windows
    are read by `parse_bound`, so neither accepts a date-time the trust gate refuses or reads an
    offset differently. Rows `red_proofs.toml#relation-time-without-offset-read-as-utc`,
    `red_proofs.toml#graph-expansion-time-without-offset-read-as-utc`."""
    effective, start, end = _relation_temporal_fields(
        {"effective_at": "2026-12-05T00:30:00+01:00", "valid_until": "2026-12-06"}
    )
    assert effective == datetime(2026, 12, 4, 23, 30, tzinfo=UTC)
    assert start is None
    assert end == parse_bound("2026-12-06", "valid_until", end_of_day=True)
    assert "offset" in _refusal(_relation_temporal_fields, {"effective_at": "2026-12-05T00:30"})
    assert temporal_bounds("2026-12-05T00:30:00+01:00", None) == (datetime(2026, 12, 4, 23, 30, tzinfo=UTC), None)
    assert "offset" in _refusal(temporal_bounds, "2026-12-05T00:30", None)


def test_an_unrepresentable_utc_instant_uses_the_validity_refusal() -> None:
    """See `red_proofs.toml#validity-utc-overflow-escapes-refusal`."""
    try:
        parse_bound("0001-01-01T00:30:00+01:00", "valid_from")
    except (ValueError, OverflowError) as exc:
        assert isinstance(exc, ValueError)
    else:
        pytest.fail("the UTC conversion was outside the supported calendar")


def test_a_window_between_utc_ticks_raises_a_package_value_error() -> None:
    """See `red_proofs.toml#validity-empty-window-loses-recall-error`."""
    with pytest.raises(ValueError, match="no representable UTC instant") as error:
        validity_bounds({
            "valid_from": "2026-12-05T00:30:00.0000001Z",
            "valid_until": "2026-12-05T00:30:00.0000009Z",
        })
    assert isinstance(error.value, RecallError)


def test_offset_minutes_must_be_less_than_an_hour() -> None:
    """See `red_proofs.toml#validity-offset-minutes-normalized`."""
    assert _refusal(parse_bound, "2026-12-05T00:30:00+00:60", "valid_from") != "accepted"
    assert parse_bound("2026-12-05T00:30:00+0059", "valid_from") == datetime(2026, 12, 4, 23, 31, tzinfo=UTC)


def test_graph_relation_values_keep_horizontal_whitespace_compatibility() -> None:
    """See `red_proofs.toml#graph-relation-validity-whitespace-rejected`."""
    assert _refusal(_relation_temporal_fields, {"effective_at": " 2026-12-05T00:30:00+01:00 "}) == "accepted"
    effective, _, _ = _relation_temporal_fields({"effective_at": " 2026-12-05T00:30:00+01:00 "})
    assert effective == datetime(2026, 12, 4, 23, 30, tzinfo=UTC)


def test_a_memo_supersession_at_one_instant_survives_graph_storage(tmp_path: Path) -> None:
    """See `red_proofs.toml#graph-point-supersession-dropped`."""
    at = datetime(2026, 12, 5, 9, tzinfo=UTC)
    with closing(_indexed(tmp_path, {
        "a.md": {},
        "b.md": {
            "supersedes": "a.md",
            "valid_from": "2026-12-05T10:00:00+01:00",
            "valid_until": "2026-12-05T09:00:00Z",
        },
    })) as store:
        store.rebuild_semantic_graph()
        with closing(sqlite3.connect(store.path)) as conn:
            graph = load_graph(conn, store.tenant)
        assert graph is not None
        bounds = [(r.valid_from, r.valid_until) for r in graph.relations if r.relation == "supersedes"]
        assert bounds == [(at, at)]
        assert _successors(store, "a.md", at) == ("b.md",)
    assert "after valid_from" in _refusal(_relation_temporal_fields, {
        "valid_from": "2026-12-05T09:00:00Z",
        "valid_until": "2026-12-05T09:00:00Z",
    })


def test_lite_dashboard_updates_around_an_instant_on_the_same_day(tmp_path: Path, monkeypatch) -> None:
    """See `red_proofs.toml#dashboard-validity-uses-noon`, `red_proofs.toml#dashboard-timed-state-cached`,
    and `red_proofs.toml#dashboard-forgotten-window-cached`.
    """
    from recall.dashboard import corpus, lite_db
    from recall.dashboard.db import DashboardDB

    hour = 8

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 5, hour, tzinfo=tz)

    monkeypatch.setattr("recall.dashboard.corpus_projection.datetime", Clock)
    monkeypatch.setattr(lite_db, "datetime", Clock)
    with closing(_indexed(tmp_path, {
        "a.md": {},
        "b.md": {"supersedes": "a.md", "valid_from": "2026-12-05T10:00:00Z"},
    })) as store:
        db = DashboardDB("sqlite:///" + store.path.as_posix())
        before = corpus.corpus_graph(db, store.tenant)
        assert {n["id"]: n["state"] for n in before["nodes"]} == {"a.md": "current", "b.md": "not_yet_valid"}
        hour = 11
        after = corpus.corpus_graph(db, store.tenant)
        assert {n["id"]: n["state"] for n in after["nodes"]} == {"a.md": "superseded", "b.md": "current"}
        detail = corpus.source_detail(db, store.tenant, "a.md")
        assert detail is not None
        assert (detail["state"], detail["superseded_by"]) == ("superseded", "b.md")

        source = next(chunk.source for chunk in store.iter_chunks() if Path(chunk.source).name == "b.md")
        assert store.delete_sources([source], mark_forgotten=True) == 1
        hour = 8
        before_forget_window = corpus.corpus_graph(db, store.tenant)
        assert {n["id"]: n["state"] for n in before_forget_window["nodes"]} == {"a.md": "current"}
        hour = 11
        after_forget_window = corpus.corpus_graph(db, store.tenant)
        assert {n["id"]: n["state"] for n in after_forget_window["nodes"]} == {"a.md": "superseded"}


def test_validity_uses_the_memo_scalar_guard(monkeypatch) -> None:
    """See `red_proofs.toml#validity-scalar-guard-skipped`."""
    from recall import frontmatter, frontmatter_validity

    assert frontmatter.has_line_break is frontmatter_validity.has_line_break
    monkeypatch.setattr(frontmatter_validity, "has_line_break", lambda value: True)
    assert _refusal(parse_bound, "2026-12-05T00:30:00Z", "valid_from") != "accepted"


@pytest.mark.parametrize("prepared", [False, True], ids=["written", "prepared-with-file"])
def test_a_legacy_timestamp_can_replay_only_an_already_published_memo(
    tmp_path: Path, prepared: bool
) -> None:
    """See `red_proofs.toml#remember-refuses-a-published-legacy-validity-retry`."""
    folder = MemoFolder(tmp_path / "assistant")
    stamp = "2026-12-05/00:30:00Z"
    text = "FX quotes cache for 5 s."
    body = f"---\nvalid_from: {stamp}\n---\n{text}\n"
    original = write_memo(
        folder.folder, folder.ledger_path, body, kind="note", author=ASSISTANT_AUTHOR,
        supersedes=None, request_id="first", expected_revision=None, include_receipt=True,
    )
    memo = folder.folder / f"{original['memo_id']}.md"
    before = memo.read_bytes()
    if prepared:
        journal = json.loads(folder.ledger_path.read_text(encoding="utf-8"))
        journal["authors"].pop(original["memo_id"])
        journal["requests"]["first"]["state"] = "prepared"
        journal["requests"]["first"].pop("at")
        folder.ledger_path.write_text(json.dumps(journal), encoding="utf-8")
    replay = folder.write(text, valid_from=stamp, request_id="first")
    assert replay.get("memo_id") == original["memo_id"], replay
    assert replay["receipt"]["revision"] == original["receipt"]["revision"]
    assert replay["receipt"]["replayed"] is True
    assert memo.read_bytes() == before
    assert folder.write(text + " Changed.", valid_from=stamp, request_id="first").get(
        "conflict"
    ) == "request_mismatch"
    assert "refused" in folder.write(text, valid_from=stamp, request_id="fresh")
    assert list(folder.folder.glob("*.md")) == [memo]


def test_an_authored_relation_with_one_representable_instant_round_trips(tmp_path: Path) -> None:
    """See `red_proofs.toml#graph-authored-point-after-rounding-dropped`."""
    expected = datetime(2026, 12, 5, 0, 30, 0, 1, tzinfo=UTC)
    with closing(_indexed(tmp_path, {"a.md": {"recall_graph": json.dumps({
        "entities": [
            {"name": "Quote cache", "kind": "concept"},
            {"name": "Latency policy", "kind": "decision"},
        ],
        "relations": [{
            "relation": "supports", "subject": "Quote cache", "object": "Latency policy",
            "valid_from": "2026-12-05T01:30:00.0000009+01:00",
            "valid_until": "2026-12-05T00:30:00.000001Z",
        }],
    })}})) as store:
        store.rebuild_semantic_graph()
        with closing(sqlite3.connect(store.path)) as conn:
            graph = load_graph(conn, store.tenant)
        assert graph is not None
        bounds = [(r.valid_from, r.valid_until) for r in graph.relations if r.relation == "supports"]
        assert bounds == [(expected, expected)]


def test_a_supersession_between_ticks_never_hides_the_predecessor(tmp_path: Path) -> None:
    """See `red_proofs.toml#supersession-empty-rounded-window-goes-active` and
    `red_proofs.toml#planner-forgets-an-empty-validity-window`.
    """
    at = datetime(2026, 12, 5, 0, 30, tzinfo=UTC)
    with closing(_chunks(tmp_path, {
        "a.md": {},
        "b.md": {
            "supersedes": "a.md",
            "valid_from": "2026-12-05T01:30:00.0000001+01:00",
            "valid_until": "2026-12-05T00:30:00.0000002Z",
        },
        "c.md": {},
        "d.md": {
            "supersedes": "c.md",
            "valid_from": "2026-12-05T00:30:00.0000003Z",
            "valid_until": "2026-12-05T00:30:00.0000002Z",
        },
    })) as store:
        for clock in (at, at + timedelta(microseconds=1), at + MINUTE):
            assert _verdict(store, "a.md", clock)[0] == "ok"
            assert _verdict(store, "c.md", clock)[0] == "superseded"

        projection = build_reasoning_graph(list(store.iter_chunks()), tenant_id="test", generation_id="test")
        lineage = _lineage(projection)
        assert tuple(Path(step).name for step in lineage.successor_path("a.md", now=at)) == ()
        assert tuple(Path(step).name for step in lineage.successor_path("c.md", now=at)) == ("d.md",)


@pytest.mark.parametrize("closed", [True, False], ids=["closed", "open"])
def test_a_supersession_past_the_last_utc_tick_never_hides_the_predecessor(
    tmp_path: Path, closed: bool
) -> None:
    """See `red_proofs.toml#validity-clock-ceiling-becomes-unknown`."""
    successor = {"supersedes": "a.md", "valid_from": "9999-12-31T23:59:59.9999991Z"}
    if closed:
        successor["valid_until"] = "9999-12-31T23:59:59.9999992Z"
    with closing(_chunks(tmp_path, {"a.md": {}, "b.md": successor})) as store:
        for clock in (datetime(2026, 12, 5, tzinfo=UTC), datetime.max.replace(tzinfo=UTC)):
            assert _verdict(store, "a.md", clock)[0] == "ok"
