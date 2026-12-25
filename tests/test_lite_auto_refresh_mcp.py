"""The MCP server refreshes a lite store on its own (`recall_mcp.lite_refresh`).

- R9 `before_retrieval` indexes a memo written since the last check before it returns, and a second
  call inside the interval does not look at the folder at all.
- R9b a failing check never fails the retrieval that asked for it.
- R10 the real lifespan runs a catch-up refresh at start, a search refreshes first, and
  `recall_stats` reports the last refresh.
- R11 a successful refresh clears the retry time a failure set, so the rescue rebuild a later
  forget asks for is not held back by it; R11b the same for a person's refresh the server adopts.
- W1 to W3 a failing refresh is told: a warning on search answers (W2b) and refusals (W2), until a
  refresh succeeds (W1), and a `refresh` check in `recall doctor` (W3).

Red proof, 2026-10-12, on Linux: each mutation alone, the named test failing in its own assertion,
then restored and green (3 passed):
- M9a (R9) `before_retrieval`: the interval check made `if False:`: "a check inside the interval walked the folder"
- M9b (R9) `before_retrieval`: no bounded wait (`self._kick()` without `join`): "the retrieval ran before
  the new memo was indexed"
- M9c (R9b) `before_retrieval`: catches only ValueError: "the check raised into the retrieval: OSError"
- M10a (R10) lifespan: `lite_refresher.start()` made `pass`: "no catch-up refresh at start"
- M10b (R10) `_run_retrieval_tool.execute`: `before_retrieval()` made `pass`: "the search did not refresh first"
- M10c (R10) `recall_stats`: the `refresh` field not filled: "recall_stats has no refresh"

Warning tests (2026-10-13), each mutation alone on Linux, red in its own assertion, then restored:
- MW1 (W1) the failure not cleared on success: "the warning outlived a successful refresh"
- MW2 (W2) the refusal built without the warning: the ToolError payload has no refresh_warning
- MW2b (W2b) the result not given the warning: no refresh_warning in an answered search
- MW3 (W3) the doctor's refresh check not yielded: "no failed-refresh warning"
- MW4 (W4) `_refreshed_elsewhere` never adopts a person's success: "the warning outlived a person's
  successful refresh"
- MW4b (W4b) the warning not cleared on a return to the refreshed snapshot: "the warning outlived the
  folder's return to its last good state"
- MW3b (W3b) the doctor ignores the current snapshot: status `warn` for a failure left behind

Deferred pass (2026-10-13), each mutation alone on Linux, red in its own assertion:
- MD6 (D6, NUM-001) only NaN rejected: an infinite wait is kept (capped, not the default)
- MD7 (D7, ENV-003) an unrecognised switch value turns the refresh on: a refresher was built
- MD8 (D8, PERF-004) the check's snapshot not handed over: "3 walks for one check and the refresh it started"
- MD9 (D9, BUG-006) `stop` does not wait: "stop returned before the running refresh finished"
- MD10 (D10, BUG-006 wiring) the lifespan's `stop` call removed: "the server closed the store without
  stopping its refresher"

File names (owner decision 2026-10-13), each mutation alone on Linux:
- MK1 (K1, and N5 in tests/test_lite_mcp.py) `recall_index` keys to the indexed folder again: "one file,
  two names" / "forget by file name deleted nothing"
- MK2 (K2) every store keyed to RECALL_INDEX_ROOT: "a non-lite store was keyed to RECALL_INDEX_ROOT"
- MR21 (R2-1, review BUG-001) the pre-check decides on folder-relative names again: "source 'memo-000.md'
  denied"
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import recall_mcp.lite_refresh as auto
from recall.index_fingerprint import METADATA_RULE_VERSION
from recall.lite import LiteStore
from recall.lite.refresh import Outcome, RefreshReport
from recall_mcp.lite_refresh import LiteAutoRefresher
from tests.test_lite_calibration import DIM, ContentWordEmbedder, _write_memos
from tests.test_lite_mcp import COFFEE, TEA, _fact_memo, _serve, lite_env  # noqa: F401  # the fixture is used by name


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[LiteStore, Path, Clock]]:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    root = tmp_path / "memory"
    _write_memos(root, 3)
    with LiteStore(tmp_path / ".recall" / "memory.db", dim=DIM) as store:
        yield store, root, Clock()


def _refresher(store: LiteStore, root: Path, clock: Clock) -> LiteAutoRefresher:
    return LiteAutoRefresher(store, ContentWordEmbedder(), [root], interval_s=30, wait_s=30, clock=clock)  # type: ignore[arg-type]


def _sources(store: LiteStore) -> set[str]:
    return {Path(c.source).name for c in store.iter_chunks()}


def test_a_new_memo_is_indexed_before_the_retrieval_and_checks_are_debounced(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9."""
    store, root, clock = setup
    refresher = _refresher(store, root, clock)
    refresher.start()
    refresher._kick()[0].join(30)
    assert "memo-002.md" in _sources(store)

    _write_memos(root, 1, start=3)
    refresher.before_retrieval()
    assert "memo-003.md" in _sources(store), "the retrieval ran before the new memo was indexed"

    walks: list[int] = []
    real = auto.snapshot
    monkeypatch.setattr(auto, "snapshot", lambda roots: walks.append(1) or real(roots))
    _write_memos(root, 1, start=4)
    clock.now += 10
    refresher.before_retrieval()
    assert walks == [], "a check inside the interval walked the folder"
    assert "memo-004.md" not in _sources(store)
    clock.now += 30
    refresher.before_retrieval()
    assert walks and "memo-004.md" in _sources(store)


def test_a_failing_check_never_fails_the_retrieval(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9b."""
    store, root, clock = setup

    def broken(roots: object) -> None:
        raise OSError("the disk went away")

    monkeypatch.setattr(auto, "snapshot", broken)
    try:
        _refresher(store, root, clock).before_retrieval()
        raised = ""
    except Exception as exc:  # noqa: BLE001  # asserted below
        raised = f"{type(exc).__name__}: {exc}"
    assert raised == "", f"the check raised into the retrieval: {raised}"


def test_the_server_refreshes_at_start_and_before_a_search(lite_env: dict[str, str]) -> None:  # noqa: F811
    """R10: RECALL_INDEX_ROOT is the folder; the store sits in a subfolder of it."""
    root = Path(lite_env["RECALL_INDEX_ROOT"])
    _write_memos(root, 3)
    env = {**lite_env, "RECALL_LITE_AUTO_REFRESH": "1", "RECALL_LITE_REFRESH_INTERVAL": "0", "RECALL_LITE_REFRESH_WAIT": "30"}

    async def body(state: dict[str, Any], call: Any) -> None:
        refresher = state["lite_refresher"]
        assert refresher is not None, "a lite server with a memo folder has no refresher"
        if refresher._thread is not None:  # never `_kick()` here: that would start the catch-up itself
            refresher._thread.join(30)
        stats = json.loads(await call("recall_stats"))
        assert stats["chunks"] > 0, f"no catch-up refresh at start: {stats}"
        assert (stats.get("refresh") or {}).get("outcome") == "refreshed", f"recall_stats has no refresh: {stats}"

        _write_memos(root, 1, start=3)
        await call("recall_search", query="serviced every spring")
        stats = json.loads(await call("recall_stats"))
        assert stats["refresh"]["indexed_files"] == 1, f"the search did not refresh first: {stats['refresh']}"

    _serve(env, body)


def test_the_server_refresh_applies_the_source_policy(lite_env: dict[str, str], tmp_path: Path) -> None:  # noqa: F811
    """F1 (CCA SEC-001, P1): with RECALL_SOURCE_POLICY_FILE set, the automatic refresh refuses a
    denied memo and redacts an allowed one, as the server's own `recall_index` does.

    Red proof is at the consumer boundary (the real lifespan), because before the fix `refresh` had
    no policy parameter: the pre-fix server stored `closed/b.md` and the address unredacted.
    """
    root = Path(lite_env["RECALL_INDEX_ROOT"])
    (root / "open").mkdir()
    (root / "closed").mkdir()
    (root / "open" / "a.md").write_text("# Pump\n\nWrite to jo.pump@example.com about the pump.\n", encoding="utf-8")
    (root / "closed" / "b.md").write_text("# Valve\n\nThe valve plan is private.\n", encoding="utf-8")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"rules": [{"prefix": "open", "principals": [], "purposes": ["retrieval"], "redactions": ["email"]}]}), encoding="utf-8")
    env = {**lite_env, "RECALL_LITE_AUTO_REFRESH": "1", "RECALL_SOURCE_POLICY_FILE": str(policy)}

    async def body(state: dict[str, Any], call: Any) -> None:
        refresher = state["lite_refresher"]
        if refresher._thread is not None:
            refresher._thread.join(30)
        chunks = list(state["store"].iter_chunks())
        names = {Path(c.source).name for c in chunks}
        assert "b.md" not in names, f"a memo the policy denies was indexed: {sorted(names)}"
        text = " ".join(c.text for c in chunks if Path(c.source).name == "a.md")
        assert "jo.pump@example.com" not in text, f"the address was stored unredacted: {text!r}"
        assert "[REDACTED:email]" in text, f"the allowed memo was not indexed with redaction: {text!r}"

    _serve(env, body)


def test_a_running_refresh_is_not_waited_for_again(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2 (CCA PERF-001): a check that finds a refresh already running does not join it."""
    store, root, clock = setup
    release = threading.Event()

    def slow_refresh(*args: object, **kwargs: object) -> object:
        release.wait(30)
        raise RuntimeError("released")

    monkeypatch.setattr(auto, "refresh", slow_refresh)
    refresher = LiteAutoRefresher(store, ContentWordEmbedder(), [root], interval_s=30, wait_s=5, clock=clock)  # type: ignore[arg-type]
    try:
        refresher.start()
        started = time.monotonic()
        refresher.before_retrieval()
        waited = time.monotonic() - started
    finally:
        release.set()
    assert waited < 2.0, f"the check waited {waited:.1f}s on a refresh it did not start"


def test_a_failing_refresh_backs_off(setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch) -> None:
    """F3 (CCA PERF-002): the same folder failing again is not retried on every interval."""
    store, root, clock = setup
    calls: list[int] = []

    def failing(store_: object, roots: list[Path], *args: object, **kwargs: object) -> RefreshReport:
        calls.append(1)
        return RefreshReport(Outcome.FAILED, "the embedder is down", fingerprint=auto.snapshot(roots).fingerprint)

    monkeypatch.setattr(auto, "refresh", failing)
    refresher = LiteAutoRefresher(store, ContentWordEmbedder(), [root], interval_s=30, wait_s=5, clock=clock)  # type: ignore[arg-type]
    for _ in range(4):
        refresher.before_retrieval()
        clock.now += 31
    assert len(calls) == 2, f"an unchanged failing folder was retried {len(calls)} times in 4 intervals"


def test_a_success_clears_the_backoff_a_failure_left(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11. A failure sets a retry time at least `MIN_BACKOFF_S` away; a success on a changed folder
    cleared the failure and the backoff but not that time, so the rescue rebuild a later forget
    asks for waited it out while every unscoped search refused (CCA deferred pass, 2026-11-19).

    Red proof, on the test host: against master 69aaa90bd it failed with "the rebuild after a
    forget waited out the backoff of a failure a success had already cleared"."""
    store, root, clock = setup
    fingerprint = auto.snapshot([root]).fingerprint
    outcomes = [(Outcome.FAILED, fingerprint + "-then"), (Outcome.REFRESHED, fingerprint), (Outcome.REFRESHED, fingerprint)]
    calls: list[Outcome] = []

    def scripted(*args: object, **kwargs: object) -> RefreshReport:
        outcome, seen = outcomes.pop(0)
        calls.append(outcome)
        return RefreshReport(outcome, "scripted", fingerprint=seen)

    monkeypatch.setattr(auto, "refresh", scripted)
    monkeypatch.setattr(auto, "embedder_refusal", lambda *args: None)
    refresher = _refresher(store, root, clock)
    refresher._kick()[0].join(30)  # fails: the next retry is at least MIN_BACKOFF_S away
    assert refresher._retry_at > clock.now + 31, "the backoff no longer spans the check below"
    refresher._kick()[0].join(30)  # the folder as it is now refreshes
    assert refresher.warning() is None
    # A forget changes the memory without its folder, so no artifact is in force for it.
    monkeypatch.setattr(refresher, "_rescue_stale", lambda: True)
    clock.now += 31
    refresher.before_retrieval()
    assert len(calls) == 3, "the rebuild after a forget waited out the backoff of a failure a success had already cleared"


def test_a_person_s_success_clears_the_backoff_too(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11b. The same for a failing snapshot a person's `recall lite refresh` brought current,
    which the server adopts (`_refreshed_elsewhere`).

    Red proof, on the test host: against master 69aaa90bd, and with `_retry_at` reset only in
    `_run`, it failed with "the rebuild after a forget waited out the backoff a person's refresh had
    already cleared"."""
    store, root, clock = setup
    fingerprint = auto.snapshot([root]).fingerprint
    calls: list[Outcome] = []

    def scripted(*args: object, **kwargs: object) -> RefreshReport:
        calls.append(Outcome.FAILED if len(calls) < 2 else Outcome.REFRESHED)
        return RefreshReport(calls[-1], "scripted", fingerprint=fingerprint)

    monkeypatch.setattr(auto, "refresh", scripted)
    monkeypatch.setattr(auto, "embedder_refusal", lambda *args: None)
    refresher = _refresher(store, root, clock)
    # Fails twice on the folder as it is: the backoff doubles, to two checks past this one.
    refresher._kick()[0].join(30)
    refresher._kick()[0].join(30)
    assert refresher._retry_at > clock.now + 2 * 31, "the backoff no longer spans the two checks below"
    # A person's refresh brings that snapshot current; the next check adopts it.
    monkeypatch.setattr(auto, "read_state", lambda db: {"last_success": {"fingerprint": fingerprint, "stated": "s", "metadata_rule": METADATA_RULE_VERSION}})
    clock.now += 31
    refresher.before_retrieval()
    assert len(calls) == 2 and refresher.warning() is None, "the person's success was not adopted"
    monkeypatch.setattr(refresher, "_rescue_stale", lambda: True)
    clock.now += 31
    refresher.before_retrieval()
    assert len(calls) == 3, "the rebuild after a forget waited out the backoff a person's refresh had already cleared"


def test_a_success_from_before_the_metadata_rule_is_not_adopted(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing refresh must not adopt a success recorded without the current metadata rule.

    Failure caught: after an upgrade the state holds the old success with an unchanged fingerprint;
    adopting it clears the failure and its warning though the folder was never read for scopes."""
    store, root, clock = setup
    fingerprint = auto.snapshot([root]).fingerprint
    monkeypatch.setattr(
        auto, "refresh", lambda *args, **kwargs: RefreshReport(Outcome.FAILED, "scripted", fingerprint=fingerprint)
    )
    monkeypatch.setattr(auto, "embedder_refusal", lambda *args: None)
    refresher = _refresher(store, root, clock)
    refresher._kick()[0].join(30)
    assert refresher.warning() is not None
    success: dict[str, object] = {"fingerprint": fingerprint, "stated": "s"}
    monkeypatch.setattr(auto, "read_state", lambda db: {"last_success": success})
    assert not refresher._refreshed_elsewhere(fingerprint)
    assert refresher.warning() is not None, "a success without the metadata rule was adopted"
    success["metadata_rule"] = METADATA_RULE_VERSION
    assert refresher._refreshed_elsewhere(fingerprint)
    assert refresher.warning() is None


def test_a_failing_refresh_warns_until_one_succeeds(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """W1: the refresher reports why refreshing fails, and stops once a refresh succeeds."""
    store, root, clock = setup
    outcomes = [Outcome.FAILED, Outcome.REFRESHED]

    def scripted(store_: object, roots: list[Path], *args: object, **kwargs: object) -> RefreshReport:
        return RefreshReport(outcomes.pop(0), "over the index budget", fingerprint=auto.snapshot(roots).fingerprint + "x")

    monkeypatch.setattr(auto, "refresh", scripted)
    refresher = LiteAutoRefresher(store, ContentWordEmbedder(), [root], interval_s=0, wait_s=5, clock=clock)  # type: ignore[arg-type]
    refresher._kick()[0].join(30)
    warning = refresher.warning()
    assert warning is not None and "over the index budget" in warning, warning
    refresher._kick()[0].join(30)
    assert refresher.warning() is None, "the warning outlived a successful refresh"


def test_the_agent_is_told_when_the_refresh_is_refused(lite_env: dict[str, str]) -> None:  # noqa: F811
    """W2: over the budget, the search answer (or its refusal) carries the reason to the agent."""
    root = Path(lite_env["RECALL_INDEX_ROOT"])
    _write_memos(root, 3)
    env = {**lite_env, "RECALL_LITE_AUTO_REFRESH": "1", "RECALL_INDEX_MAX_FILES": "1"}

    async def body(state: dict[str, Any], call: Any) -> None:
        refresher = state["lite_refresher"]
        if refresher._thread is not None:
            refresher._thread.join(30)
        answer = await call("recall_search", query="serviced every spring")
        assert "refresh_warning" in answer and "RECALL_INDEX_MAX_FILES" in answer, answer

    _serve(env, body)


def test_doctor_reports_a_failed_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """W3: `recall doctor` on a lite store shows the last refresh's failure and how to look at it."""
    from recall.doctor import _lite_checks
    from recall.index_budget import IndexBudget
    from recall.lite.refresh import refresh

    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    _write_memos(tmp_path / "memory", 3)
    db = tmp_path / ".recall" / "memory.db"
    with LiteStore(db, dim=DIM) as store:
        refresh(store, [tmp_path / "memory"], ContentWordEmbedder(), budget=IndexBudget(max_files=1))  # type: ignore[arg-type]
    checks = {c.name: c for c in _lite_checks("sqlite:///" + db.as_posix(), tenant="default")}
    found = checks.get("refresh")
    assert found is not None and found.status == "warn", f"no failed-refresh warning: {sorted(checks)}"
    assert "RECALL_INDEX_MAX_FILES" in found.detail and found.fix and "recall lite refresh --check" in found.fix


def test_an_answered_search_carries_the_refresh_warning(lite_env: dict[str, str]) -> None:  # noqa: F811
    """W2b: when search answers (relaxed trust here), the warning is a field of the result."""
    root = Path(lite_env["RECALL_INDEX_ROOT"])
    _write_memos(root, 3)
    env = {**lite_env, "RECALL_LITE_AUTO_REFRESH": "1", "RECALL_INDEX_MAX_FILES": "1", "RECALL_TRUST_MODE": "development"}

    async def body(state: dict[str, Any], call: Any) -> None:
        refresher = state["lite_refresher"]
        if refresher._thread is not None:
            refresher._thread.join(30)
        answer = await call("recall_search", query="serviced every spring")
        assert not answer.startswith("RAISED"), answer
        assert "RECALL_INDEX_MAX_FILES" in (json.loads(answer).get("refresh_warning") or ""), answer

    _serve(env, body)


def test_the_warning_clears_when_a_person_refreshes_the_folder(setup: tuple[LiteStore, Path, Clock]) -> None:
    """W4 (review BUG-002): a failing server refresh, then a person's successful one: the warning goes."""
    from recall.index_budget import IndexBudget
    from recall.lite.refresh import refresh

    store, root, clock = setup
    refresher = LiteAutoRefresher(  # type: ignore[arg-type]
        store, ContentWordEmbedder(), [root], interval_s=30, wait_s=30, budget=IndexBudget(max_files=1), clock=clock
    )
    refresher.start()
    refresher._kick()[0].join(30)
    assert refresher.warning() is not None
    refresh(store, [root], ContentWordEmbedder())  # type: ignore[arg-type]  # a person, unbounded
    clock.now += 31
    refresher.before_retrieval()
    assert refresher.warning() is None, "the warning outlived a person's successful refresh"


def test_the_warning_clears_when_the_folder_returns_to_its_last_good_state(
    setup: tuple[LiteStore, Path, Clock],
) -> None:
    """W4b (review BUG-002): a memo that pushed the folder over budget is removed: the warning goes."""
    from recall.index_budget import IndexBudget

    store, root, clock = setup
    refresher = LiteAutoRefresher(  # type: ignore[arg-type]
        store, ContentWordEmbedder(), [root], interval_s=30, wait_s=30, budget=IndexBudget(max_files=3), clock=clock
    )
    refresher.start()
    refresher._kick()[0].join(30)
    assert refresher.warning() is None
    _write_memos(root, 1, start=3)
    clock.now += 31
    refresher.before_retrieval()
    assert refresher.warning() is not None, "a fourth memo over a three-file budget did not warn"
    (root / "memo-003.md").unlink()
    clock.now += 31
    refresher.before_retrieval()
    assert refresher.warning() is None, "the warning outlived the folder's return to its last good state"


def test_doctor_does_not_report_a_failure_the_folder_has_left_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """W3b (review BUG-003): refreshed, then over budget and refused, then reverted: doctor is ok."""
    from recall.doctor import _lite_checks
    from recall.index_budget import IndexBudget
    from recall.lite.refresh import refresh

    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    root = tmp_path / "memory"
    _write_memos(root, 3)
    db = tmp_path / ".recall" / "memory.db"
    with LiteStore(db, dim=DIM) as store:
        refresh(store, [root], ContentWordEmbedder())  # type: ignore[arg-type]
        _write_memos(root, 1, start=3)
        refresh(store, [root], ContentWordEmbedder(), budget=IndexBudget(max_files=3))  # type: ignore[arg-type]
    (root / "memo-003.md").unlink()
    checks = {c.name: c for c in _lite_checks("sqlite:///" + db.as_posix(), tenant="default")}
    assert checks["refresh"].status == "ok", checks["refresh"]



def test_a_non_finite_wait_falls_back_to_the_default() -> None:
    """D6 (deferred NUM-001): an infinite wait would make the bounded join raise and be skipped."""
    from recall_mcp.lite_refresh import DEFAULT_WAIT_S, _seconds

    assert _seconds({"W": "inf"}, "W", DEFAULT_WAIT_S) == DEFAULT_WAIT_S
    assert _seconds({"W": "1e300"}, "W", DEFAULT_WAIT_S) <= threading.TIMEOUT_MAX


def test_an_unreadable_switch_turns_the_refresh_off(setup: tuple[LiteStore, Path, Clock]) -> None:
    """D7 (deferred ENV-003): "disable" means off, not the default on."""
    store, root, _clock = setup
    env = {"RECALL_INDEX_ROOT": str(root), "RECALL_LITE_AUTO_REFRESH": "disable"}
    assert LiteAutoRefresher.from_env(store, ContentWordEmbedder(), env) is None  # type: ignore[arg-type]


def test_the_check_walks_the_folder_once_for_the_refresh_it_starts(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """D8 (deferred PERF-004): the refresh reuses the check's snapshot; only the in-lane one is new."""
    import recall.lite.refresh as refresh_mod

    store, root, clock = setup
    walks: list[int] = []
    real = refresh_mod.snapshot

    def counting(roots: object) -> object:
        walks.append(1)
        return real(roots)  # type: ignore[arg-type]

    monkeypatch.setattr(refresh_mod, "snapshot", counting)
    monkeypatch.setattr(auto, "snapshot", counting)
    refresher = _refresher(store, root, clock)
    refresher.before_retrieval()
    assert len(walks) == 2, f"{len(walks)} walks for one check and the refresh it started"


def test_stop_waits_for_a_running_refresh_and_starts_no_more(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """D9 (deferred BUG-006): the lifespan stops the refresher before it closes the store."""
    store, root, clock = setup
    release = threading.Event()
    finished: list[int] = []

    def slow(*args: object, **kwargs: object) -> RefreshReport:
        release.wait(5)
        finished.append(1)
        return RefreshReport(Outcome.REFRESHED, "done", fingerprint="x")

    monkeypatch.setattr(auto, "refresh", slow)
    refresher = _refresher(store, root, clock)
    refresher.start()
    threading.Timer(0.3, release.set).start()
    refresher.stop(timeout_s=10)
    assert finished == [1], "stop returned before the running refresh finished"
    thread, started = refresher._kick()
    assert (thread, started) == (None, False), "a stopped refresher started another refresh"



def test_the_server_stops_its_refresher_before_closing_the_store(
    lite_env: dict[str, str], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """D10 (BUG-006 wiring, architect advisory 1): the lifespan's finally calls `stop`."""
    _write_memos(Path(lite_env["RECALL_INDEX_ROOT"]), 3)
    stopped: list[int] = []
    real = LiteAutoRefresher.stop

    def recording(self: LiteAutoRefresher, timeout_s: float = 10.0) -> None:
        stopped.append(1)
        real(self, timeout_s)

    monkeypatch.setattr(LiteAutoRefresher, "stop", recording)

    async def body(state: dict[str, Any], call: Any) -> None:
        assert state["lite_refresher"] is not None

    _serve({**lite_env, "RECALL_LITE_AUTO_REFRESH": "1"}, body)
    assert stopped == [1], "the server closed the store without stopping its refresher"



def test_both_indexers_give_a_file_one_name(lite_env: dict[str, str]) -> None:  # noqa: F811
    """K1 (owner decision 2026-10-13): `recall_index` on `mem/` files the memo first, a refresh of
    RECALL_INDEX_ROOT follows (it skips the unchanged file), and the RECALL_INDEX_ROOT-relative name
    forgets it. Before the decision the first indexer's name (`memo-003.md`) stuck."""
    from recall.lite.refresh import refresh

    root = Path(lite_env["RECALL_INDEX_ROOT"])
    _write_memos(root / "mem", 4)

    async def body(state: dict[str, Any], call: Any) -> None:
        await call("recall_index", path=str(root / "mem"))
        refresh(state["store"], [root], state["embedder"])
        forgot = json.loads(await call("recall_forget", sources=["mem/memo-003.md"]))
        assert forgot["chunks_removed"] == 1, f"one file, two names: {forgot}"

    _serve(lite_env, body)


def test_a_postgres_server_keeps_the_indexed_folders_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """K2 (owner decision 2026-10-13): only a lite store keys to RECALL_INDEX_ROOT."""
    import recall_mcp.indexing as indexing
    from recall.index import IndexStats

    _write_memos(tmp_path / "mem", 2)
    seen: dict[str, object] = {}

    class Recorder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def _index_path(self, path: object, files: object = None, key_root: object = "unset") -> IndexStats:
            seen["key_root"] = key_root
            return IndexStats(files=0, chunks=0)

    monkeypatch.setattr(indexing, "Indexer", Recorder)
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    indexing.index_memory(object(), ContentWordEmbedder(), str(tmp_path / "mem"),  # type: ignore[arg-type]
                          env={"RECALL_INDEX_ROOT": str(tmp_path)})
    assert seen == {"key_root": None}, f"a non-lite store was keyed to RECALL_INDEX_ROOT: {seen}"



def test_recall_index_checks_the_policy_on_the_names_it_stores(lite_env: dict[str, str], tmp_path: Path) -> None:  # noqa: F811
    """R2-1 (review BUG-001): a policy allowing `mem` admits `recall_index` of `mem/` on a lite server,
    whose names are RECALL_INDEX_ROOT-relative; the pre-check used to decide on `memo-000.md` and refuse."""
    root = Path(lite_env["RECALL_INDEX_ROOT"])
    _write_memos(root / "mem", 2)
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"rules": [{"prefix": "mem", "principals": [], "purposes": ["indexing"], "redactions": []}]}),
                      encoding="utf-8")
    env = {**lite_env, "RECALL_SOURCE_POLICY_FILE": str(policy)}

    async def body(state: dict[str, Any], call: Any) -> None:
        answer = await call("recall_index", path=str(root / "mem"))
        assert "denied" not in answer and "RAISED" not in answer, answer

    _serve(env, body)


def test_the_server_does_not_refresh_a_store_switched_away_from_its_embedder(
    setup: tuple[LiteStore, Path, Clock],
) -> None:
    """Owner decision 2026-11-06 (item 5): the server's own refresh asks the question `recall lite
    refresh` asks. Invariant: a store that records another embedder spec than the server's
    RECALL_EMBEDDER is not refreshed, and the agent is told why. Failure caught: the server
    re-embedded a store a person had switched, undoing the switch.

    Red proof, 2026-11-06 on the remote test host: with `refusal = embedder_refusal(...)` in
    `recall_mcp.lite_refresh.LiteAutoRefresher._run` replaced by `refusal = None`, this failed at
    the indexed-memo assertion (the server refreshed); restored, it passed. The check then moved
    under the write lane (CCA STAKES-002): with `refusal_env=self._env` removed from that call,
    it failed the same way, 2026-11-06."""
    store, root, clock = setup
    store.record_embedder_spec("switched-words", profile="")
    refresher = LiteAutoRefresher(  # type: ignore[arg-type]
        store, ContentWordEmbedder(), [root], interval_s=30, wait_s=30, clock=clock,
        env={"RECALL_EMBEDDER": "content-words"},
    )
    refresher.start()
    refresher._kick()[0].join(30)
    assert _sources(store) == set(), f"the server refreshed a switched store: {_sources(store)}"
    warning = refresher.warning() or ""
    assert "records the embedder 'switched-words'" in warning and "recall setup --lite" in warning, warning


def test_a_refresh_asks_the_embedder_guard_under_the_write_lane(setup: tuple[LiteStore, Path, Clock]) -> None:
    """CCA STAKES-002 (run 20261106T215302Z). Invariant: `refresh(refusal_env=...)` asks
    `embedder_refusal` inside the write lane, so a switch that committed while the refresh queued
    stops it before anything is embedded. Failure caught: the server asked before queueing, then
    re-embedded with the embedder the switch had replaced.

    Red proof, 2026-11-06 on the remote test host: with the `refusal_env is not None` block of
    `recall.lite.refresh._refresh_locked` removed, this failed at the outcome assertion
    (`Outcome.REFRESHED`); restored, it passed."""
    from recall.lite.refresh import refresh

    store, root, _ = setup
    store.record_embedder_spec("switched-words", profile="")
    report = refresh(store, [root], ContentWordEmbedder(), refusal_env={"RECALL_EMBEDDER": "content-words"})  # type: ignore[arg-type]
    assert report.outcome is Outcome.FAILED, report.outcome
    assert "records the embedder 'switched-words'" in report.reason, report.reason
    assert _sources(store) == set(), f"the refused refresh embedded: {_sources(store)}"


def test_an_unset_server_embedder_is_compared_as_the_default_it_builds(setup: tuple[LiteStore, Path, Clock]) -> None:
    """CCA STAKES-003 (run 20261106T215302Z). Invariant: a server with no RECALL_EMBEDDER builds
    fastembed, so `embedder_refusal` compares that with the recorded spec instead of skipping the
    check. Failure caught: an unset variable passed a store recorded with another embedder.

    Red proof, 2026-11-06 on the remote test host: with `or "fastembed"` removed from
    `recall.lite.refresh.embedder_refusal`, this failed at the assertion (None); restored, it
    passed."""
    from recall.lite.refresh import embedder_refusal

    store, _, _ = setup
    store.record_embedder_spec("voyage:voyage-4", profile="")
    refusal = embedder_refusal(store, ContentWordEmbedder(), {})  # type: ignore[arg-type]
    assert refusal is not None and "this server runs 'fastembed'" in refusal, refusal


def test_a_switch_with_no_memo_change_is_reported_by_the_next_retrieval(
    setup: tuple[LiteStore, Path, Clock],
) -> None:
    """CCA ENV-002 (run 20261106T215302Z). Invariant: when the store is switched away from the
    server's embedder and no memo changes, the next retrieval check still asks the guard and its
    warning says why. Failure caught: no refresh started, so the switch went unreported.

    Red proof, 2026-11-06 on the remote test host: with `refusal = embedder_refusal(...)` in the
    unchanged branch of `recall_mcp.lite_refresh.LiteAutoRefresher.before_retrieval` replaced by
    `refusal = None`, this failed at the warning assertion; restored, it passed."""
    store, root, clock = setup
    refresher = LiteAutoRefresher(  # type: ignore[arg-type]
        store, ContentWordEmbedder(), [root], interval_s=30, wait_s=30, clock=clock,
        env={"RECALL_EMBEDDER": "content-words"},
    )
    refresher.start()
    refresher._kick()[0].join(30)
    refresher.before_retrieval()
    assert refresher.warning() is None, refresher.warning()
    store.record_embedder_spec("switched-words", profile="")
    clock.now += 31
    refresher.before_retrieval()
    warning = refresher.warning() or ""
    assert "records the embedder 'switched-words'" in warning, warning


def test_an_unreadable_embedder_record_refuses_rather_than_passes(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CCA DAT-003 (deferred pass of run 20261106T215302Z). Invariant: when the store's meta cannot
    be read, `embedder_refusal` refuses instead of reading it as "nothing recorded". Failure
    caught: a failed read skipped the spec and profile checks, so the server refreshed unguarded.

    Red proof, 2026-11-07 on the remote test host: with `meta = lite_file_meta(store.path)`
    restored to `... or {}` and the `if meta is None:` block removed in
    `recall.lite.refresh.embedder_refusal`, this failed at the assertion (None); restored, it
    passed."""
    import recall.lite.inspect as inspect_mod
    from recall.lite.refresh import embedder_refusal

    store, _, _ = setup
    monkeypatch.setattr(inspect_mod, "lite_file_meta", lambda path: None)
    refusal = embedder_refusal(store, ContentWordEmbedder(), {"RECALL_EMBEDDER": "content-words"})  # type: ignore[arg-type]
    assert refusal is not None and "could not be read" in refusal, refusal


# A provider error that echoes its request (CCA SEC-001): the canary stands for a key in a URL.
_CANARY = "CANARY-7f3a"
_PROVIDER_ERROR = f"POST https://embed.invalid/v1/embed?api_key={_CANARY} returned 401"


@pytest.mark.parametrize("stage", ["index", "atomic rescue", "semantic graph"])
def test_an_exception_s_text_stays_local_and_a_client_is_told_its_type(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """E1 (CCA SEC-001, owner decision 2026-11-18): each failing stage keeps the whole text in the
    state file, and `client_reason` gives an MCP client the type only.

    Red proof, 2026-11-18, on Linux: for each stage, its `report.error_type = ...` line in
    `recall.lite.refresh._refresh_locked` deleted, the node
    `test_an_exception_s_text_stays_local_and_a_client_is_told_its_type[<stage>]` failed at
    "a client was told the exception's text"; restored, all three passed.
    """
    import recall.lite.atomic as atomic_mod
    import recall.lite.calibration as calibration_mod
    import recall.lite.refresh as refresh_mod

    store, root, _ = setup

    def provider_failure(*args: object, **kwargs: object) -> Any:
        raise RuntimeError(_PROVIDER_ERROR)

    if stage == "index":
        monkeypatch.setattr(calibration_mod, "ensure_calibrated", provider_failure)
    elif stage == "atomic rescue":
        monkeypatch.setattr(atomic_mod, "ensure_rescue_artifact", provider_failure)
    else:
        monkeypatch.setattr(store, "rebuild_semantic_graph", provider_failure)
    report = refresh_mod.refresh(store, [root], ContentWordEmbedder())  # type: ignore[arg-type]
    assert report.outcome is Outcome.FAILED, report.reason
    last = refresh_mod.read_state(store.path)["last"]
    assert _CANARY in last["reason"], f"the state file lost the full error: {last}"
    told = refresh_mod.client_reason(last["reason"], last["error_type"])
    assert _CANARY not in told, f"a client was told the exception's text: {told}"
    assert "RuntimeError" in told and "recall lite refresh --check" in told, told


def test_recall_stats_tells_a_client_only_the_exception_s_type(
    lite_env: dict[str, str], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """E2 (CCA SEC-001): `recall_stats.refresh.reason` carries no exception text.

    Red proof, 2026-11-18, on Linux: `recall_stats` in `recall_mcp.server_memory_admin` given the
    state file's `last` unchanged again; this test failed at "recall_stats served the exception's
    text"; restored, it passed.
    """
    import recall.lite.calibration as calibration_mod
    import recall.lite.refresh as refresh_mod

    root = Path(lite_env["RECALL_INDEX_ROOT"])
    _write_memos(root, 3)

    def provider_failure(*args: object, **kwargs: object) -> Any:
        raise RuntimeError(_PROVIDER_ERROR)

    monkeypatch.setattr(calibration_mod, "ensure_calibrated", provider_failure)
    db = Path(lite_env["RECALL_DSN"].removeprefix("sqlite:///"))
    with LiteStore(db, dim=DIM) as store:
        refresh_mod.refresh(store, [root], ContentWordEmbedder())  # type: ignore[arg-type]

    async def body(state: dict[str, Any], call: Any) -> None:
        refresh = json.loads(await call("recall_stats")).get("refresh") or {}
        assert refresh.get("outcome") == "failed", f"no failed refresh to serve: {refresh}"
        assert _CANARY not in json.dumps(refresh), f"recall_stats served the exception's text: {refresh}"
        assert "RuntimeError" in refresh["reason"], refresh

    _serve(lite_env, body)


@pytest.mark.parametrize("path", ["report", "raised"])
def test_the_search_warning_tells_only_the_exception_s_type(
    setup: tuple[LiteStore, Path, Clock], monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """E3 (CCA SEC-001): the warning on every search, whether the refresh reported the failure
    or raised it.

    Red proof, 2026-11-18, on Linux, each mutation alone in `recall_mcp.lite_refresh._run`:
    `self._failure = report.reason` again failed node `[report]`, and
    `self._failure = f"{type(exc).__name__}: {exc}"` again failed node `[raised]`, both at "the
    search warning carried the exception's text"; restored, both passed.
    """
    store, root, clock = setup

    def failing(store_: object, roots: list[Path], *args: object, **kwargs: object) -> RefreshReport:
        if path == "raised":
            raise RuntimeError(_PROVIDER_ERROR)
        return RefreshReport(
            Outcome.FAILED,
            f"RuntimeError: {_PROVIDER_ERROR}",
            fingerprint=auto.snapshot(roots).fingerprint,
            error_type="RuntimeError",
        )

    monkeypatch.setattr(auto, "refresh", failing)
    refresher = LiteAutoRefresher(store, ContentWordEmbedder(), [root], interval_s=0, wait_s=5, clock=clock)  # type: ignore[arg-type]
    refresher._kick()[0].join(30)
    warning = refresher.warning() or ""
    assert "RuntimeError" in warning, f"no warning for the failing refresh: {warning!r}"
    assert _CANARY not in warning, f"the search warning carried the exception's text: {warning}"

@pytest.mark.parametrize("tool", ["recall_search", "recall_evidence"])
def test_strict_retrieval_refuses_while_startup_refresh_is_pending(
    lite_env: dict[str, str],  # noqa: F811  # pytest fixture
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
) -> None:
    """red_proofs.toml#lite-strict-startup-refresh-gate"""
    from tests.test_lite_mcp import QUESTION

    root = Path(lite_env["RECALL_INDEX_ROOT"])
    _write_memos(root, 48)
    old = root / "memo-007.md"
    original = old.read_text(encoding="utf-8")
    new = root / "replacement.md"

    async def seed(state: dict[str, Any], call: Any) -> None:
        await call("recall_index", path=str(root))
        control = json.loads(await call("recall_evidence", query=QUESTION))
        assert any(item["source"] == old.name for item in control["items"]), control

    _serve(lite_env, seed)
    new.write_text(f"---\nsupersedes: {old.name}\n---\n{original}", encoding="utf-8")
    old.write_text(original + "\nArchived checklist.\n", encoding="utf-8")
    ready, release = threading.Event(), threading.Event()
    real_refresh = auto.refresh

    def held_refresh(*args: Any, **kwargs: Any) -> RefreshReport:
        ready.set()
        assert release.wait(10), "test never released the startup refresh"
        return real_refresh(*args, **kwargs)

    monkeypatch.setattr(auto, "refresh", held_refresh)
    env = {**lite_env, "RECALL_LITE_AUTO_REFRESH": "1", "RECALL_LITE_REFRESH_WAIT": "0"}

    async def body(state: dict[str, Any], call: Any) -> None:
        assert ready.wait(5), "the startup refresh never started"
        try:
            result = await call(tool, query=QUESTION)
            assert result.startswith("RAISED ToolError:"), f"{tool} served the pre-refresh index"
            refusal = json.loads(result.removeprefix("RAISED ToolError: "))
            assert refusal["code"] == "LITE_REFRESH_NOT_READY", refusal
            assert not {"hits", "items", "evidence"} & refusal.keys(), refusal
        finally:
            release.set()
        state["lite_refresher"]._thread.join(10)
        evidence = json.loads(await call("recall_evidence", query=QUESTION))
        sources = {item["source"] for item in evidence["items"]}
        assert new.name in sources and old.name not in sources, evidence

    _serve(env, body)


@pytest.mark.parametrize("surface", ["plain", "assistant"])
def test_strict_current_facts_refuses_while_startup_refresh_is_pending(
    lite_env: dict[str, str],  # noqa: F811  # pytest fixture
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
) -> None:
    """red_proofs.toml#lite-strict-current-facts-refresh-gate"""
    root = Path(lite_env["RECALL_INDEX_ROOT"])
    memo = root / "decision.md"
    _fact_memo(memo, TEA)
    env = {**lite_env, "RECALL_STATED_FACT_SOURCES": memo.name, "RECALL_TRUST_MODE": "strict"}
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", memo.name)
    if surface == "assistant":
        env["RECALL_ASSISTANT_MEMOS"] = str(root / "assistant")

    async def seed(state: dict[str, Any], call: Any) -> None:
        await call("recall_index", path=str(root))
        current = json.loads(await call("recall_current_facts", subject="user"))
        assert [row["fact"]["object"] for row in current["facts"]] == ["tea"], current

    _serve(env, seed)
    _fact_memo(memo, COFFEE)
    ready, release = threading.Event(), threading.Event()
    real_refresh = auto.refresh

    def held_refresh(*args: Any, **kwargs: Any) -> RefreshReport:
        ready.set()
        assert release.wait(10), "test never released the startup refresh"
        return real_refresh(*args, **kwargs)

    monkeypatch.setattr(auto, "refresh", held_refresh)
    env.update(RECALL_LITE_AUTO_REFRESH="1", RECALL_LITE_REFRESH_WAIT="0")

    async def body(state: dict[str, Any], call: Any) -> None:
        assert ready.wait(5), "the startup refresh never started"
        try:
            result = await call("recall_current_facts", subject="user")
            assert result.startswith("RAISED ToolError:"), f"{surface} served the pre-refresh facts: {result}"
            refusal = json.loads(result.removeprefix("RAISED ToolError: "))
            assert refusal["code"] == "LITE_REFRESH_NOT_READY", refusal
            assert not {"facts", "contested", "sources"} & refusal.keys(), refusal
        finally:
            release.set()
        state["lite_refresher"]._thread.join(10)
        current = json.loads(await call("recall_current_facts", subject="user"))
        assert current["served_state"] == "ok", current
        assert [row["fact"]["object"] for row in current["facts"]] == ["coffee"], current

    _serve(env, body)
