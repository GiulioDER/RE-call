from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from recall.guards import gap_warning, staleness


def test_gap_warning_true_when_all_scores_below_threshold():
    assert gap_warning([0.10, 0.22, 0.30]) is True


def test_gap_warning_false_when_any_score_meets_threshold():
    assert gap_warning([0.10, 0.61, 0.30]) is False


def test_gap_warning_true_on_empty():
    assert gap_warning([]) is True


def test_gap_warning_respects_custom_threshold():
    assert gap_warning([0.4], threshold=0.3) is False


def test_staleness_stale_when_older_than_max_age():
    now = datetime(2026, 7, 6, tzinfo=timezone.utc)
    old = now - timedelta(days=5)
    r = staleness(old, now, timedelta(days=2))
    assert r.stale is True
    assert r.age == timedelta(days=5)


def test_staleness_fresh_when_within_max_age():
    now = datetime(2026, 7, 6, tzinfo=timezone.utc)
    recent = now - timedelta(hours=1)
    r = staleness(recent, now, timedelta(days=2))
    assert r.stale is False


def test_staleness_stale_when_never_indexed():
    now = datetime(2026, 7, 6, tzinfo=timezone.utc)
    r = staleness(None, now, timedelta(days=2))
    assert r.stale is True
    assert r.newest_indexed_at is None


def test_gap_warning_requires_a_finite_score_at_the_floor():
    """Cites red_proofs.toml#gap-warning-ignores-undefined-scores."""
    assert gap_warning([float("nan"), 0.4]) is True
    assert gap_warning([float("inf"), 0.4]) is True
    assert gap_warning([float("nan"), 0.5]) is False


def test_staleness_uses_elapsed_time_during_clock_change():
    """Cites red_proofs.toml#staleness-accounts-for-clock-offset-changes."""
    class RepeatedHour(tzinfo):
        def utcoffset(self, instant: datetime | None) -> timedelta | None:
            return timedelta(hours=-4 - instant.fold) if instant is not None else None

    zone = RepeatedHour()
    indexed = datetime(2026, 11, 1, 1, 25, tzinfo=zone)
    now = indexed.replace(fold=1)

    report = staleness(indexed, now, timedelta(minutes=30))

    assert report.age == timedelta(hours=1)
    assert report.stale is True


def test_staleness_keeps_naive_arithmetic_and_rejects_mixed_timestamps():
    indexed = datetime(2026, 11, 1, 1, 25)
    now = indexed + timedelta(minutes=30)

    assert staleness(indexed, now, timedelta(hours=1)).age == timedelta(minutes=30)
    with pytest.raises(TypeError):
        staleness(indexed, now.replace(tzinfo=timezone.utc), timedelta(hours=1))
