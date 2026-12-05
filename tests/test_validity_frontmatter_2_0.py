"""Validity Frontmatter 2.0 (not yet published): its test vectors, run against RE-call.

Section 11.4's sixty six bound values go through `recall.frontmatter.parse_bound`, each to its
interpreted instant at microsecond resolution or to a refusal. Vectors 1 to 32 (sections 11.1,
11.2, 11.3 and 11.5) are corpora read by the trust gate, each document written at the instant
the spec says it was first recorded. The tables are copied from the spec as data; each test cites
its row in `tests/red_proofs.toml`.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from recall import eval_clock
from recall.embeddings import HashingEmbedder
from recall.frontmatter import parse_bound
from recall.lite import LiteStore
from recall.types import Chunk
from tests.conftest import dev_search

DIM = 64
QUERY = "fx quote cache lifetime"

BOUND_VECTORS_2_0 = [
    pytest.param('2026-12-05', 'valid_from', '2026-12-05T00:00:00.000000Z', id='B1'),
    pytest.param('2026-12-05', 'valid_until', '2026-12-05T23:59:59.999999Z', id='B2'),
    pytest.param('2026-2-1', 'valid_from', '2026-02-01T00:00:00.000000Z', id='B3'),
    pytest.param('2026-02-1', 'valid_from', '2026-02-01T00:00:00.000000Z', id='B4'),
    pytest.param('20261205', 'valid_from', '2026-12-05T00:00:00.000000Z', id='B5'),
    pytest.param('2026-W49-6', 'valid_from', '2026-12-05T00:00:00.000000Z', id='B6'),
    pytest.param('2026W496', 'valid_until', '2026-12-05T23:59:59.999999Z', id='B7'),
    pytest.param('2026-W53-7', 'valid_from', '2027-01-03T00:00:00.000000Z', id='B8'),
    pytest.param('0026-02-01', 'valid_from', '0026-02-01T00:00:00.000000Z', id='B9'),
    pytest.param('2026-12-05T00:30:00+01:00', 'valid_from', '2026-12-04T23:30:00.000000Z', id='B10'),
    pytest.param('2026-12-05T00:30:00.345+0100', 'valid_from', '2026-12-04T23:30:00.345000Z', id='B11'),
    pytest.param('2026-12-05T00:30:00+01', 'valid_from', '2026-12-04T23:30:00.000000Z', id='B12'),
    pytest.param('2026-12-05T00:30:00+01:00:30', 'valid_from', '2026-12-04T23:29:30.000000Z', id='B13'),
    pytest.param('2026-12-05T00:30:00+013000', 'valid_from', '2026-12-04T23:00:00.000000Z', id='B14'),
    pytest.param('2026-12-05T00:30:00-00:00', 'valid_from', '2026-12-05T00:30:00.000000Z', id='B15'),
    pytest.param('2026-12-05 00:30:00+01:00', 'valid_from', '2026-12-04T23:30:00.000000Z', id='B16'),
    pytest.param('2026-12-05t00:30:00z', 'valid_from', '2026-12-05T00:30:00.000000Z', id='B17'),
    pytest.param('2026-12-05T00:30+01:00', 'valid_from', '2026-12-04T23:30:00.000000Z', id='B18'),
    pytest.param('2026-12-05T00+01:00', 'valid_from', '2026-12-04T23:00:00.000000Z', id='B19'),
    pytest.param('20261205T003000Z', 'valid_from', '2026-12-05T00:30:00.000000Z', id='B20'),
    pytest.param('20261205T00:30:00Z', 'valid_from', '2026-12-05T00:30:00.000000Z', id='B21'),
    pytest.param('2026-12-05T0030Z', 'valid_from', '2026-12-05T00:30:00.000000Z', id='B22'),
    pytest.param('2026-W49-6T00:30:00Z', 'valid_from', '2026-12-05T00:30:00.000000Z', id='B23'),
    pytest.param('2026W496T003000Z', 'valid_from', '2026-12-05T00:30:00.000000Z', id='B24'),
    pytest.param('2026-12-05T00:30:00,5Z', 'valid_from', '2026-12-05T00:30:00.500000Z', id='B25'),
    pytest.param('2026-2-1T00:30:00Z', 'valid_from', '2026-02-01T00:30:00.000000Z', id='B26'),
    pytest.param('2026-12-05T24:00:00+01:00', 'valid_until', '2026-12-05T23:00:00.000000Z', id='B27'),
    pytest.param('2026-12-05T24:00Z', 'valid_from', '2026-12-06T00:00:00.000000Z', id='B28'),
    pytest.param('2027-01-01T00:30:00+01:00', 'valid_from', '2026-12-31T23:30:00.000000Z', id='B29'),
    pytest.param('2026-12-05T09:00:00.0001Z', 'valid_from', '2026-12-05T09:00:00.000100Z', id='B30'),
    pytest.param('2026-12-05T09:00:00.0009Z', 'valid_until', '2026-12-05T09:00:00.000900Z', id='B31'),
    pytest.param('2026-12-05T00:30:00', 'valid_from', None, id='B32'),
    pytest.param('2026-12-05 00:30', 'valid_from', None, id='B33'),
    pytest.param('20261205T003000', 'valid_from', None, id='B34'),
    pytest.param('2026-12-05/00:30:00Z', 'valid_from', None, id='B35'),
    pytest.param('2026-12-05_00:30:00Z', 'valid_from', None, id='B36'),
    pytest.param('2026-12-05+01:00', 'valid_from', None, id='B37'),
    pytest.param('2026-12-05Z', 'valid_from', None, id='B38'),
    pytest.param('2026-W49T00:30:00Z', 'valid_from', None, id='B39'),
    pytest.param('2026-W49', 'valid_from', None, id='B40'),
    pytest.param('2026-W496', 'valid_from', None, id='B41'),
    pytest.param('2026-339', 'valid_from', None, id='B42'),
    pytest.param('2026-339T00:30:00Z', 'valid_from', None, id='B43'),
    pytest.param('2026-12-05T00:30.5Z', 'valid_from', None, id='B44'),
    pytest.param('2026-12-05T00:30:00.Z', 'valid_from', None, id='B45'),
    pytest.param('2026-12-05T00:30:00 +01:00', 'valid_from', None, id='B46'),
    pytest.param('2026-12-05T00:30:00+01:00:30.5', 'valid_from', None, id='B47'),
    pytest.param('2026-12-05T00:30:00UTC', 'valid_from', None, id='B48'),
    pytest.param('2026-12-05T00:30:00 Europe/Rome', 'valid_from', None, id='B49'),
    pytest.param('+2026-12-05', 'valid_from', None, id='B50'),
    pytest.param('26-12-05', 'valid_from', None, id='B51'),
    pytest.param('2026-12-05T0Z', 'valid_from', None, id='B52'),
    pytest.param('2026-12-05T00:30:00+1:00', 'valid_from', None, id='B53'),
    pytest.param('2026-12-05T00:30:00\u221201:00', 'valid_from', None, id='B54'),
    pytest.param('2026-12-05T23:59:60Z', 'valid_from', None, id='B55'),
    pytest.param('2026-12-05T24:00:01Z', 'valid_from', None, id='B56'),
    pytest.param('2026-12-05T24:30Z', 'valid_from', None, id='B57'),
    pytest.param('2026-12-05T24:00:00.5Z', 'valid_from', None, id='B58'),
    pytest.param('2026-12-05T00:30:00+24:00', 'valid_from', None, id='B59'),
    pytest.param('2026-12-05T00:30:00+01:60', 'valid_from', None, id='B60'),
    pytest.param('2026-13-01', 'valid_from', None, id='B61'),
    pytest.param('2026-02-30', 'valid_from', None, id='B62'),
    pytest.param('2026-02-30T00:30:00Z', 'valid_from', None, id='B63'),
    pytest.param('2025-W53-1', 'valid_from', None, id='B64'),
    pytest.param('2026-W49-8', 'valid_from', None, id='B65'),
    pytest.param('2026-12-05T00:60:00Z', 'valid_from', None, id='B66'),
]


def _read(value: str, key: str) -> str | None:
    """The bound `value` names, as text at microsecond resolution, or None for a refusal: a plain
    value, so a reader that accepts or refuses wrongly fails the test's own assertion."""
    try:
        bound = parse_bound(value, key, end_of_day=key == "valid_until")
    except ValueError:
        return None
    return bound.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


@pytest.mark.parametrize(("value", "key", "expected"), BOUND_VECTORS_2_0)
def test_validity_frontmatter_2_0_bound_vectors(value: str, key: str, expected: str | None) -> None:
    """Section 11.4, row by row. B39, B40, B42, B43, B48 and B49 have no row: each is refused for
    want of a form, and no plausible single change of the reader was found that reads it. The
    other rows are in
    red_proofs.toml#validity-bare-until-loses-its-day
    red_proofs.toml#validity-bound-basic-date-unread
    red_proofs.toml#validity-bound-basic-offset-unread
    red_proofs.toml#validity-bound-basic-time-unread
    red_proofs.toml#validity-bound-basic-week-unread
    red_proofs.toml#validity-bound-calendar-needs-padding
    red_proofs.toml#validity-bound-comma-fraction-unread
    red_proofs.toml#validity-bound-date-found-anywhere
    red_proofs.toml#validity-bound-day-clamped-to-month
    red_proofs.toml#validity-bound-empty-fraction-read
    red_proofs.toml#validity-bound-end-of-day-refused
    red_proofs.toml#validity-bound-fraction-on-a-minute
    red_proofs.toml#validity-bound-from-date-starts-at-day-end
    red_proofs.toml#validity-bound-lower-case-z-unread
    red_proofs.toml#validity-bound-milliseconds-only
    red_proofs.toml#validity-bound-offset-fraction-read
    red_proofs.toml#validity-bound-offset-hour-24
    red_proofs.toml#validity-bound-offset-hour-only-unread
    red_proofs.toml#validity-bound-offset-on-a-date-read
    red_proofs.toml#validity-bound-offset-seconds-unread
    red_proofs.toml#validity-bound-one-digit-hour
    red_proofs.toml#validity-bound-one-digit-offset-hour
    red_proofs.toml#validity-bound-past-end-of-day-read
    red_proofs.toml#validity-bound-seconds-required
    red_proofs.toml#validity-bound-separator-upper-t-only
    red_proofs.toml#validity-bound-separator-widened red_proofs.toml#validity-bound-sixty-read
    red_proofs.toml#validity-bound-space-before-offset
    red_proofs.toml#validity-bound-two-digit-year-read
    red_proofs.toml#validity-bound-typographic-minus-read
    red_proofs.toml#validity-bound-week-counted-from-new-year
    red_proofs.toml#validity-bound-week-mixed-form-read
    red_proofs.toml#validity-instant-cut-to-its-day
    red_proofs.toml#validity-instant-cut-to-its-utc-day
    red_proofs.toml#validity-instant-offset-ignored
    red_proofs.toml#validity-instant-until-runs-to-day-end
    red_proofs.toml#validity-naive-date-time-read-as-utc
    red_proofs.toml#validity-offset-minutes-normalized"""
    assert _read(value, key) == expected


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        pytest.param("valid_from", "2026-12-05T09:00:00.000001Z", id="start-rounds-up"),
        pytest.param("valid_until", "2026-12-05T09:00:00.000000Z", id="end-rounds-down"),
    ],
)
def test_a_fraction_finer_than_a_microsecond_never_widens_the_window(key: str, expected: str) -> None:
    """Section 5.4 at this reader's resolution: a start rounds up and an end rounds down.
    red_proofs.toml#validity-bound-fine-end-rounded-up
    red_proofs.toml#validity-bound-fine-start-not-rounded-up
    red_proofs.toml#validity-bound-fraction-on-a-minute
    red_proofs.toml#validity-instant-cut-to-its-day
    red_proofs.toml#validity-instant-cut-to-its-utc-day
    red_proofs.toml#validity-instant-until-runs-to-day-end"""
    assert _read("2026-12-05T09:00:00.0000001Z", key) == expected


def _at(text: str) -> datetime:
    """An evaluation or knowledge instant as the tables write it; a date alone is its UTC midnight."""
    at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return at if at.tzinfo is not None else at.replace(tzinfo=UTC)


@contextmanager
def _clock(at: datetime | None) -> Iterator[None]:
    if at is None:
        yield
        return
    eval_clock.install(lambda: at)
    try:
        yield
    finally:
        eval_clock.uninstall()


@contextmanager
def _corpus(tmp_path: Path, docs: dict[str, dict[str, str]], recorded: dict[str, str]) -> Iterator[LiteStore]:
    """Each document written to the store at its first recorded instant, in that order, past the
    indexer's own refusal of a window it cannot read (vectors 4, 16 and 21 to 24)."""
    embedder = HashingEmbedder(dim=DIM)
    with closing(LiteStore(tmp_path / "m.db", dim=DIM)) as store:
        for name in sorted(docs, key=lambda doc: recorded.get(doc, "")):
            chunk = Chunk(id=f"/c/{name}", source=f"/c/{name}", text=QUERY, metadata={"file": name, "ord": 0, **docs[name]})
            with _clock(_at(recorded[name]) if name in recorded else None):
                store.upsert([chunk], embedder.embed([chunk.text]))
        yield store


def _verdict(store: Any, file: str, at: str, known: str | None = None) -> str:
    """The trust gate's verdict on `file`, with its successor, as the vector tables write it."""
    result = dev_search(store, HashingEmbedder(dim=DIM), QUERY, k=50, now=_at(at), known_as_of=_at(known) if known else None)
    hit = next((h for h in result.hits if str(h.provenance.file) == file), None)
    if hit is None:
        return "absent from the answer"
    successor = hit.validity.superseded_by
    return f"{hit.verdict} by {Path(successor).name}" if successor else hit.verdict


SECTION_11_1 = {
    "a.md": {"valid_until": "2026-06-30"},
    "b.md": {"supersedes": "[[a]]", "valid_from": "2026-07-01"},
    "c.md": {"supersedes": "b.md"},
    "d.md": {"valid_from": "2026-12-01", "valid_until": "2026-11-01"},
}
RECORDED_11_1 = {"a.md": "2026-01-10", "b.md": "2026-07-01", "c.md": "2026-08-01", "d.md": "2026-01-01"}


@pytest.mark.parametrize(
    ("file", "at", "known", "expected"),
    [
        pytest.param("a.md", "2026-08-19", None, "superseded by c.md", id="vector-1"),
        pytest.param("b.md", "2026-08-19", None, "superseded by c.md", id="vector-2"),
        pytest.param("c.md", "2026-08-19", None, "ok", id="vector-3"),
        pytest.param("d.md", "2026-08-19", None, "invalid_metadata", id="vector-4"),
        pytest.param("a.md", "2026-08-19", "2026-07-15", "superseded by b.md", id="vector-5"),
        pytest.param("c.md", "2026-08-19", "2026-07-15", "not_yet_known", id="vector-6"),
        pytest.param("a.md", "2026-08-19", "2026-01-05", "not_yet_known", id="vector-7"),
        pytest.param("a.md", "2026-05-01", "2026-06-01", "ok", id="vector-8"),
        pytest.param("a.md", "2026-08-19", "2026-06-01", "expired", id="vector-9"),
    ],
)
def test_validity_frontmatter_section_11_1(tmp_path: Path, file: str, at: str, known: str | None, expected: str) -> None:
    """Vectors 1 to 9, unchanged from 1.0. Vector 3, the head of the chain served as `ok`, has no
    row: no plausible single change of the gate was found that supersedes a document nothing
    claims. The others are in
    red_proofs.toml#successor-step-ignores-known-as-of
    red_proofs.toml#superseded-hit-is-treated-as-current
    red_proofs.toml#transaction-time-visibility-guard-is-removed
    red_proofs.toml#validity-empty-window-read red_proofs.toml#validity-expired-guard-removed"""
    with _corpus(tmp_path, SECTION_11_1, RECORDED_11_1) as store:
        assert _verdict(store, file, at, known) == expected


@pytest.mark.parametrize("file", [pytest.param("notes/policy.md", id="vector-10"), pytest.param("archive/policy.md", id="vector-11")])
def test_validity_frontmatter_section_11_1_ambiguity(tmp_path: Path, file: str) -> None:
    """Vectors 10 and 11: two documents share the resolution key, and neither is guessed at.
    red_proofs.toml#ambiguous-supersession-is-served-as-ordinary-memory"""
    docs = {"notes/policy.md": {}, "archive/policy.md": {}, "update.md": {"supersedes": "policy"}}
    with _corpus(tmp_path, docs, {}) as store:
        assert _verdict(store, file, "2026-08-19") == "ambiguous_supersession"


SECTION_11_2 = {
    "ahead.md": {"valid_from": "2026-12-05T00:30:00+01:00"},
    "behind.md": {"valid_from": "2026-12-04T20:00:00-08:00"},
    "zulu.md": {"valid_from": "2026-12-05T09:00:00Z"},
    "naive.md": {"valid_from": "2026-12-05T00:30:00"},
    "until.md": {"valid_until": "2026-12-05T00:30:00+13:00"},
    "mixed.md": {"valid_from": "2026-12-05", "valid_until": "2026-12-04T22:00:00-03:00"},
    "dst.md": {"valid_from": "2026-10-25T02:30:00+02:00", "valid_until": "2026-10-25T02:10:00+01:00"},
    "empty.md": {"valid_from": "2026-12-04T23:30:00-02:00", "valid_until": "2026-12-05T01:00:00Z"},
}


@pytest.mark.parametrize(
    ("file", "at", "expected"),
    [
        pytest.param("ahead.md", "2026-12-04T23:45:00Z", "ok", id="vector-12"),
        pytest.param("ahead.md", "2026-12-04T23:15:00Z", "not_yet_valid", id="vector-13"),
        pytest.param("behind.md", "2026-12-05T03:00:00Z", "not_yet_valid", id="vector-14"),
        pytest.param("zulu.md", "2026-12-05T09:00:00Z", "ok", id="vector-15"),
        pytest.param("naive.md", "2026-12-05T12:00:00Z", "invalid_metadata", id="vector-16"),
        pytest.param("until.md", "2026-12-04T11:30:00Z", "ok", id="vector-17"),
        pytest.param("until.md", "2026-12-04T11:30:00.001Z", "expired", id="vector-18"),
        pytest.param("mixed.md", "2026-12-05T00:30:00Z", "ok", id="vector-19"),
        pytest.param("dst.md", "2026-10-25T01:00:00Z", "ok", id="vector-20"),
        pytest.param("empty.md", "2026-12-05T00:30:00Z", "invalid_metadata", id="vector-21"),
    ],
)
def test_validity_frontmatter_section_11_2(tmp_path: Path, file: str, at: str, expected: str) -> None:
    """Vectors 12 to 21: instants, each document evaluated alone.
    red_proofs.toml#validity-bound-from-date-starts-at-day-end
    red_proofs.toml#validity-bound-offset-sign-ignored red_proofs.toml#validity-empty-window-read
    red_proofs.toml#validity-end-instant-excluded red_proofs.toml#validity-expired-guard-removed
    red_proofs.toml#validity-instant-cut-to-its-day
    red_proofs.toml#validity-instant-cut-to-its-utc-day
    red_proofs.toml#validity-instant-offset-ignored
    red_proofs.toml#validity-instant-until-runs-to-day-end
    red_proofs.toml#validity-naive-date-time-read-as-utc
    red_proofs.toml#validity-not-yet-valid-guard-removed
    red_proofs.toml#validity-start-instant-excluded"""
    with _corpus(tmp_path, {file: SECTION_11_2[file]}, {}) as store:
        assert _verdict(store, file, at) == expected


SECTION_11_3 = {
    "limits.md": {"valid_from": "2026-01-01"},
    "limits-v2.md": {"supersedes": "limits.md", "valid_from": "2026-02-30"},
    "terms.md": {"valid_from": "2026-01-01"},
    "terms-v2.md": {"supersedes": "terms", "valid_from": "2026-12-01", "valid_until": "2026-11-01"},
}


@pytest.mark.parametrize(
    ("file", "expected"),
    [
        pytest.param("limits.md", "superseded by limits-v2.md", id="vector-22"),
        pytest.param("limits-v2.md", "invalid_metadata", id="vector-23"),
        pytest.param("terms.md", "superseded by terms-v2.md", id="vector-24"),
    ],
)
def test_validity_frontmatter_section_11_3(tmp_path: Path, file: str, expected: str) -> None:
    """Vectors 22 to 24: a successor whose window cannot be read keeps its `supersedes` edge.
    red_proofs.toml#successor-unreadable-window-drops-its-claim
    red_proofs.toml#superseded-hit-is-treated-as-current
    red_proofs.toml#validity-bound-day-clamped-to-month"""
    with _corpus(tmp_path, SECTION_11_3, {}) as store:
        assert _verdict(store, file, "2026-12-05") == expected


SECTION_11_5 = {
    "fees.md": {"valid_from": "2026-01-01"},
    "fees-v2.md": {"supersedes": "fees", "valid_from": "2027-01-01"},
    "promo.md": {"valid_from": "2026-01-01"},
    "promo-v2.md": {"supersedes": "promo", "valid_from": "2026-03-01", "valid_until": "2026-06-30"},
    "rota.md": {},
    "rota-v2.md": {"supersedes": "rota", "valid_until": "2026-11-30"},
    "rota-v3.md": {"supersedes": "rota-v2", "valid_from": "2026-12-01"},
    "memo.md": {},
    "memo-v2.md": {"supersedes": "memo", "valid_from": "2026-06-01"},
    "memo-v3.md": {"supersedes": "memo-v2", "valid_until": "2026-09-30"},
    "freeze.md": {},
    "freeze-v2.md": {"supersedes": "freeze", "valid_from": "2026-12-05T12:00:00.001Z"},
    "rule.md": {},
    "rule-a.md": {"supersedes": "rule", "valid_until": "2026-06-30"},
    "rule-b.md": {"supersedes": "rule"},
}


@pytest.mark.parametrize(
    ("file", "at", "expected"),
    [
        pytest.param("fees.md", "2026-12-05T12:00:00Z", "ok", id="vector-25"),
        pytest.param("promo.md", "2026-12-05T12:00:00Z", "ok", id="vector-26"),
        pytest.param("rota.md", "2026-12-05T12:00:00Z", "superseded by rota-v3.md", id="vector-27"),
        pytest.param("rota-v2.md", "2026-12-05T12:00:00Z", "superseded by rota-v3.md", id="vector-28"),
        pytest.param("memo.md", "2026-12-05T12:00:00Z", "superseded by memo-v2.md", id="vector-29"),
        pytest.param("freeze.md", "2026-12-05T12:00:00Z", "ok", id="vector-30"),
        pytest.param("freeze.md", "2026-12-05T12:00:00.001Z", "superseded by freeze-v2.md", id="vector-31"),
        pytest.param("rule.md", "2026-12-05T12:00:00Z", "superseded by rule-b.md", id="vector-32"),
    ],
)
def test_validity_frontmatter_section_11_5(tmp_path: Path, file: str, at: str, expected: str) -> None:
    """Vectors 25 to 32: the successor window rule (section 9.3), from RE-call PR #970.
    red_proofs.toml#successor-window-ignored red_proofs.toml#successor-window-start-excluded
    red_proofs.toml#superseded-hit-is-treated-as-current
    red_proofs.toml#validity-bound-fraction-on-a-minute
    red_proofs.toml#validity-instant-cut-to-its-day
    red_proofs.toml#validity-instant-cut-to-its-utc-day"""
    with _corpus(tmp_path, SECTION_11_5, {}) as store:
        assert _verdict(store, file, at) == expected

@pytest.mark.parametrize(
    ("value", "key", "expected"),
    [
        ("9999-12-31T24:00:00+01:00", "valid_from", "9999-12-31T23:00:00.000000Z"),
        ("9999-12-31T24:00:00+01:00", "valid_until", "9999-12-31T23:00:00.000000Z"),
        ("9999-12-31T23:59:59.9999991+00:00:01", "valid_from", "9999-12-31T23:59:59.000000Z"),
        ("0001-01-01T00:00:00.9999999+00:00:01", "valid_from", "0001-01-01T00:00:00.000000Z"),
        ("9999-12-31T24:00:00Z", "valid_until", None),
    ],
    ids=["24h-start", "24h-end", "rounded-start", "first-utc-tick", "utc-overflow"],
)
def test_a_local_clock_rollover_can_normalize_inside_the_utc_range(
    value: str, key: str, expected: str | None,
) -> None:
    """See red_proofs.toml#validity-utc-normalization-overflows-before-offset."""
    assert _read(value, key) == expected
