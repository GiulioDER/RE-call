"""What a user sees when an erasure cannot take the tenant's erasure lock in time.

The backlog of the A07.2 hunt: `recall_forget` over MCP, `recall provenance erase`, and the command
line's message for a lock or a statement that ran out of time.
"""

from __future__ import annotations

import json
from contextlib import suppress
from types import SimpleNamespace

import psycopg
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from recall import cli
from recall.fact_retraction import FACT_WRITE_DSN_ENV
from recall.store import PgVectorStore
from recall.types import Chunk
from recall import memory_lifecycle as lifecycle
from recall_mcp.auth import SCOPE_FORGET
from tests.conftest import TEST_DSN, requires_db
from tests.test_fact_application_lock_cca import _erasure_lock, _free, _held, _ledger, _ledger_with_paris
from tests.test_fact_current import PARIS
from tests.test_mcp_auth_deferred_regressions import _authenticated, _ReleasingLimiter, _run, _Token


@requires_db
def test_a_forget_that_gives_up_on_the_erasure_lock_says_so_and_frees_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another session holds the erasure lock past the wait: the client reads why the forget was
    refused, its memo is kept, and its idempotency key is free for the retry, which deletes the memo.

    Red proof: red_proofs.toml#forget-lock-wait-keeps-the-reservation,
    red_proofs.toml#forget-lock-wait-bare-tool-error and
    red_proofs.toml#forget-lock-wait-names-two-holders-only.
    """
    monkeypatch.delenv(FACT_WRITE_DSN_ENV, raising=False)
    monkeypatch.setattr("recall.fact_pg.ERASURE_LOCK_WAIT_S", 0.3)
    name = _ledger().tenant_id
    limiter = _ReleasingLimiter()
    state = _authenticated(limiter)
    with PgVectorStore(TEST_DSN, 64, tenant=name) as store:
        store.upsert([Chunk("a.md#0", "a.md", "Paris.", {})], [[1.0] + [0.0] * 63])
        state["stores"] = SimpleNamespace(
            control_plane=None, get=lambda _tenant: store, get_shadow=lambda _tenant: None
        )
        raised: Exception | None = None
        with _held(_erasure_lock, name):
            try:
                _run("recall_forget", state, monkeypatch, _Token([SCOPE_FORGET], name),
                     sources=["a.md"], idempotency_key="key-1")
            except Exception as exc:  # noqa: BLE001 (the escaping exception is the observed outcome)
                raised = exc
        assert limiter.released == [(name, "key-1")], f"the key is still reserved: {raised!r}"
        assert isinstance(raised, ToolError), f"the client reads no reason: {raised!r}"
        refusal = json.loads(str(raised))
        assert refusal["error"] == "erasure_lock_busy" and "nothing was deleted" in refusal["message"]
        assert "generation gc" in refusal["message"] and "index run" in refusal["message"], (
            f"the client does not read what else may hold the lock: {refusal['message']}"
        )
        assert store.count() == 1

        lifecycle.forget_memory(store, ["a.md"])
        assert store.count() == 0, "control: the memo can be forgotten once the lock is free"


def test_only_the_wait_for_the_erasure_lock_is_reported_as_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lock timeout raised while the lock is held may follow a delete, so it is not turned into the
    refusal that says nothing was deleted.

    Red proof: red_proofs.toml#forget-lock-body-timeout-reported-as-busy
    """
    raised: Exception | None = None
    try:
        with lifecycle._erasure_lock(SimpleNamespace()):  # type: ignore[arg-type]  # a store with no ledger
            raise psycopg.errors.LockNotAvailable("a table lock, after a delete")
    except Exception as exc:  # noqa: BLE001 (the escaping exception is the observed outcome)
        raised = exc
    assert type(raised) is psycopg.errors.LockNotAvailable


@requires_db
def test_provenance_erase_waits_for_the_erasure_lock(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """While another session holds the erasure lock, as a fact application does from its card checks
    to its append, `recall provenance erase --yes` erases nothing; once it is free it erases.

    Red proof: red_proofs.toml#provenance-erase-without-the-erasure-lock
    """
    monkeypatch.delenv("PGSERVICE", raising=False)
    monkeypatch.setenv(FACT_WRITE_DSN_ENV, TEST_DSN)
    ledger = _ledger_with_paris()
    monkeypatch.setattr("recall.fact_pg.ERASURE_LOCK_WAIT_S", 0.3)
    argv = ["--dsn", TEST_DSN, "--tenant", ledger.tenant_id, "provenance", "erase", "--yes"]

    stopped: SystemExit | None = None
    with _held(_erasure_lock, ledger.tenant_id):
        try:
            cli.main(argv)
        except SystemExit as exc:
            stopped = exc
        assert [event.fact for event in ledger.events] == [PARIS], "erased under another session's lock"
    assert stopped is not None and "time limit" in str(stopped.code), stopped
    assert capsys.readouterr().out == ""

    cli.main(argv)
    assert json.loads(capsys.readouterr().out)["facts_redacted"] == 1


@pytest.mark.parametrize("error", [psycopg.errors.LockNotAvailable, psycopg.errors.QueryCanceled])
def test_a_command_stopped_by_a_time_limit_is_not_sent_to_check_its_connection(
    monkeypatch: pytest.MonkeyPatch, error: type[psycopg.Error]
) -> None:
    """Red proof: red_proofs.toml#cli-time-limit-reported-as-a-connection-problem"""

    def fail(_argv: list[str] | None) -> None:
        raise error("synthetic transport detail")

    monkeypatch.setattr(cli, "_main", fail)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["provenance", "erase"])
    message = str(stopped.value.code)
    assert "time limit" in message and "Try again" in message
    assert "synthetic transport detail" not in message


@requires_db
@pytest.mark.parametrize("fails", [False, True], ids=["erased", "refused"])
def test_the_erasure_lock_is_free_as_soon_as_the_erasure_ends(
    monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """PostgreSQL frees a closed session's locks when its backend exits, which is after `close`
    returns: a receipt stored right after a forget was refused as if the forget still ran. Here the
    backend never exits (`red_proofs.toml#erasure-lock-outlives-the-erasure`)."""
    ledger = _ledger()
    session = ledger._connect()
    close = session.close
    monkeypatch.setattr(session, "close", lambda: None)
    monkeypatch.setattr(ledger, "_connect", lambda: session)
    try:
        with suppress(ValueError), ledger.erasure_lock(shared=False):
            assert not _free(_erasure_lock, ledger.tenant_id), "the erasure does not hold its lock"
            if fails:
                raise ValueError("the erasure is refused")
        assert _free(_erasure_lock, ledger.tenant_id), "the lock outlived the erasure"
    finally:
        close()


def test_an_interrupt_while_the_erasure_lock_is_released_still_closes_its_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl-C during the release: the closed session is what frees the lock then
    (`red_proofs.toml#erasure-lock-session-left-open-by-an-interrupt`)."""
    closed: list[bool] = []

    def execute(statement: str, *_args: object) -> None:
        if "unlock" in statement:
            raise KeyboardInterrupt

    ledger = _ledger()
    monkeypatch.setattr(
        ledger, "_connect", lambda: SimpleNamespace(execute=execute, close=lambda: closed.append(True))
    )
    with suppress(KeyboardInterrupt), ledger.erasure_lock(shared=False):
        pass
    assert closed == [True], "the session that holds the lock was left open"
