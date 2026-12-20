"""Observed rates for threshold calibration and evaluation reporting."""
from __future__ import annotations


def fraction_true(flags: list[bool]) -> float:
    """Mean of boolean flags; NaN on empty input — a rate with no data is NOT a score.

    (0.0-on-empty would read as a PERFECT superseded-trust rate and a CATASTROPHIC accuracy at
    the same time; NaN forces publishers to render 'n/a' instead of a fake number.)
    """
    if not flags:
        return float("nan")
    return sum(1 for f in flags if f) / len(flags)


def false_confident_rate(gap_warnings: list[bool]) -> float:
    """Given the `gap_warning` flags for the UNANSWERABLE queries, the fraction where the system
    was (wrongly) confident — i.e. gap_warning was False. Lower is better; this is the guard's job.

    NaN on empty, like every other rate here: a config with no unanswerable queries has not
    earned a 0.00 "the guard never failed", and publishing one beside genuinely measured rates
    is exactly the unearned-pass this module's NaN convention exists to prevent.
    """
    return fraction_true([not g for g in gap_warnings])
