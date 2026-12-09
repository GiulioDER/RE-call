"""The BEAM arm's calibration must REACH the retrieval call, not merely be accepted.

Prior work: searched with ``docs_search(source_type="memory", ...)``.
[[project-recall-beam-bestconfig-blocked-2026-07-28]] recorded that the shipped 0.50 cosine floor
starves **14 of 60 questions (23.3%)** on voyage-4-large. No prior test covered the wiring.

⚠️ **That starvation figure does NOT transfer to this code path, and this file must not be read as
evidence for it.** Measured 2026-08-07 on the 300 scored BEAM questions with the index built here:
54 (18.0%) have a top cosine below 0.50 and **none was withheld**; a 0.30 arm and a 0.50 arm
returned identical memory counts on all 300, every question receiving the full k=45. So the cosines
DO fall below the floor and the floor does not act. The reason is
``TrustPolicy.development()``, which degrades instead of refusing — see
``test_describe_records_that_the_gate_could_not_fire``.

The wiring below is still correct and is what a strict-policy run would need. It is simply not
load-bearing on the research path, and the artifact now says so rather than implying a control that
never operated.

Why a test and not an inspection
--------------------------------
`trusted_search` resolves a calibration from the store through ``resolve_calibration`` — a method
that lives on the generation store and NOT on the ``PgVectorStore`` this arm hands it. So the
lookup misses silently, the status falls to ``"missing"``, and the run proceeds on the 0.50
constant with nothing in the output saying so. A calibration that is constructed, stored on the
system object, and then never passed down would look identical from the outside: the flag would be
accepted, the log line would print a threshold, and every question would still run on the default.

That is the shape these tests exist to make impossible. They assert on the kwargs the retrieval
call actually receives.
"""
from __future__ import annotations

import pytest

from benchmarks.beam.systems import BeamRecallSystem

#: Benchmark-harness coverage, not product coverage; product CI can deselect with
#: `-m 'not benchharness'`.
pytestmark = pytest.mark.benchharness


class _Calibration:
    """Stands in for `recall.calibration.Calibration` — identity is what is asserted on."""

    threshold = 0.3
    certified = False


class _Hit:
    def __init__(self) -> None:
        self.chunk = type("C", (), {"text": "a memory", "metadata": {"file": "turn_0000.md"}})()


class _Result:
    abstained = False
    hits: list = []


class _FakeStore:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __enter__(self) -> "_FakeStore":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


@pytest.fixture()
def captured(monkeypatch):
    """Patch the two names `retrieve` looks up, where it looks them up, and capture the kwargs.

    They are patched on `benchmarks.beam.systems`, never on `recall.store` or
    `recall.eval._research_trust`: building the system imports modules for the first time, and one
    that binds `from recall.store import PgVectorStore` under a patch at the source keeps the fake
    after the patch is undone, failing a later test elsewhere in the run.
    """
    seen: dict = {}

    def _fake_research_search(store, embedder, question, **kwargs):
        seen.update(kwargs)
        seen["question"] = question
        return _Result()

    import benchmarks.beam.systems as systems_mod

    monkeypatch.setattr(systems_mod, "PgVectorStore", _FakeStore)
    monkeypatch.setattr(systems_mod, "research_search", _fake_research_search)
    return seen


def _system(**kwargs) -> BeamRecallSystem:
    system = BeamRecallSystem("postgresql://unused/db", embedder_name="hashing", **kwargs)
    # `retrieve` refuses before ingest; the tenant is all it needs and ingest would want a corpus.
    system._tenant = "beam-1m-0"
    return system


def test_a_first_import_under_the_fixture_binds_the_real_names(captured) -> None:
    """A module first imported while `captured` is active must not keep a fake.

    red_proofs.toml#beam-wiring-fixture-patches-store-at-source,
    red_proofs.toml#beam-wiring-fixture-patches-search-at-source.
    """
    _system()

    from recall.eval._research_trust import research_search
    from recall.store import PgVectorStore

    assert PgVectorStore is not _FakeStore, "recall.store was patched at its source"
    assert research_search.__module__ == "recall.eval._research_trust", (
        "recall.eval._research_trust was patched at its source"
    )


def test_calibration_reaches_research_search(captured) -> None:
    """The assertion that makes the flag mean something."""
    cal = _Calibration()
    _system(calibration=cal).retrieve("where did they study?")

    assert "calibration" in captured, "research_search was called without a calibration kwarg"
    assert captured["calibration"] is cal, "a DIFFERENT calibration object arrived"


def test_no_calibration_passes_none_explicitly(captured) -> None:
    """The default path must still pass the kwarg, so the two states are distinguishable."""
    _system().retrieve("where did they study?")

    assert "calibration" in captured
    assert captured["calibration"] is None


def test_describe_records_which_gate_produced_the_numbers(captured) -> None:
    """An artifact whose false-abstention rate cannot be interpreted is not a result."""
    calibrated = _system(calibration=_Calibration()).describe()["calibration"]
    assert calibrated["source"] == "explicit"
    assert calibrated["threshold"] == 0.3
    assert calibrated["certified"] is False

    # CONTRACT CHANGE, finding CODE-007/ENV-013: `threshold` is a float in BOTH branches now.
    # It used to be prose ("library default 0.50") on the uncalibrated path, which made the
    # published field uncomputable and duplicated a named constant that could drift.
    from recall.guards import DEFAULT_GAP_THRESHOLD

    uncalibrated = _system().describe()["calibration"]
    assert uncalibrated["source"] == "library-default"
    assert uncalibrated["certified"] is False
    assert uncalibrated["threshold"] == DEFAULT_GAP_THRESHOLD


def test_the_other_retrieval_knobs_still_arrive(captured) -> None:
    """Threading one kwarg through must not displace the ones already relied on."""
    _system(k=45, candidate_k=250).retrieve("q")

    assert captured["k"] == 45
    assert captured["candidate_k"] == 250
    assert captured["reranker"] is None


def test_describe_records_that_the_gate_could_not_fire(captured) -> None:
    """The label must name what actually happened, not a control that never operated.

    Measured on the 300 scored questions: 54 (18.0%) have a top cosine below the 0.50 default and
    none was withheld, because `research_search` runs `TrustPolicy.development()`, which degrades
    rather than refusing. An artifact reporting only a threshold would invite its false-abstention
    rate to be read as evidence about a gate that never fired.
    """
    # CONTRACT CHANGE, finding DOC-001/DOC-002/BUG-002. This test previously asserted "the
    # threshold does NOT cull" on a system built WITH a calibration — locking in a false claim.
    # `recall/trust.py` blanks verdicts only when `calibration is None`; the explicit-calibration
    # branch preserves them, so on that path the trust layer really does cull and abstain.
    calibrated = _system(calibration=_Calibration()).describe()["trust_policy"]
    assert calibrated["mode"] == "development"
    assert calibrated["enforced"] is True, "an explicit calibration IS enforced"
    assert "culls hits" in calibrated["note"]

    # The control: with no calibration the old statement is the true one.
    uncalibrated = _system().describe()["trust_policy"]
    assert uncalibrated["enforced"] is False
    assert "culls nothing" in uncalibrated["note"]


def test_the_policy_flag_is_derived_not_asserted(captured) -> None:
    """If the harness switches to strict, the artifact must follow on its own."""
    import benchmarks.beam.systems as systems_mod
    from recall.trust_policy import TrustPolicy

    strict = TrustPolicy.strict_policy()
    original = systems_mod.RESEARCH_POLICY
    try:
        systems_mod.RESEARCH_POLICY = strict
        policy = _system().describe()["trust_policy"]
        assert policy["mode"] == "strict"
        assert policy["enforced"] is True
    finally:
        systems_mod.RESEARCH_POLICY = original


def test_stamp_fit_set_preserves_calibration_on_write_failure(tmp_path, monkeypatch):
    """DAT-001: pre-fix direct rewrite truncates the saved calibration on write failure."""
    import json
    from pathlib import Path

    from benchmarks.beam.calibrate import _stamp_fit_set
    from recall import atomic_write

    path = tmp_path / "calibration.json"
    original = b'{"threshold": 0.8}'
    path.write_bytes(original)
    _stamp_fit_set(path, [2, 1])
    payload = json.loads(path.read_text())
    assert payload.get("fit_on_conversations") == [1, 2] and payload["threshold"] == 0.8
    original = path.read_bytes()
    real_write = Path.write_text

    def broken_write(target, data, **kwargs):
        if target == path:
            target.write_bytes(data[:4].encode())
            raise OSError("synthetic disk failure")
        return real_write(target, data, **kwargs)

    def broken_replace(*args):
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(Path, "write_text", broken_write)
    monkeypatch.setattr(atomic_write.os, "replace", broken_replace)
    with pytest.raises(OSError, match="synthetic disk failure"):
        _stamp_fit_set(path, [2, 1])
    assert path.read_bytes() == original
