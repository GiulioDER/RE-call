"""A route change serves the supersession standing the tenant had, whichever generation it promotes.

Holds, approvals and removal records are stored per generation table, so before
`recall.supersession_carry` a cutover or a rollback served whatever the promoted table happened to
hold. The two rows `red_proofs.toml#supersession-cutover-carries-nothing` and
`#supersession-rollback-carries-nothing` leave the carry out of each command; one row per rule of
the carry is cited where the rule is tested.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import pytest

from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.index_lock import ENV_ALLOW_CONCURRENT, ConcurrentIndex, single_writer
from recall.store import PgVectorStore
from recall.types import Chunk
from tests.conftest import requires_db
from tests.test_enterprise_integration import DIM, _Fixture

pytestmark = requires_db

OLD = "The billing port is 5401.\n"
NEW = "---\nsupersedes: old\n---\nThe billing port is 5402.\n"
UNDECLARED = "The billing port is 5402.\n"
State = tuple[dict[str, str], dict[str, tuple[str, ...]]]
HELD: State = ({}, {"old.md": ("new.md",)})
IN_EFFECT: State = ({"old.md": "new.md"}, {})
NEITHER: State = ({}, {})


class Tenant:
    """One tenant's notes, the generation it is served from, and the one built apart from it."""

    def __init__(self, enterprise: _Fixture, folder: Path, active: PgVectorStore, shadow: PgVectorStore) -> None:
        self.enterprise = enterprise
        self.control = enterprise.control
        self.active = active
        self.shadow = shadow
        self.new = folder / "new.md"
        self.folder = folder
        (folder / "old.md").write_text(OLD, encoding="utf-8")
        self.new.write_text(NEW, encoding="utf-8")

    def index(self, store: PgVectorStore, via: str) -> None:
        Indexer(store, HashingEmbedder(dim=DIM), indexed_via=via).index_path(self.folder)

    def index_undeclared(self, store: PgVectorStore) -> None:
        """Index `new.md` at a revision without its `supersedes:` line, then put the file back."""
        text = self.new.read_text(encoding="utf-8")
        self.new.write_text(UNDECLARED, encoding="utf-8")
        self.index(store, "cli_index")
        self.new.write_text(text, encoding="utf-8")

    def forget_from_both(self, store: PgVectorStore) -> None:
        tables = [self.enterprise.active_table, self.enterprise.shadow_table]
        store.delete_sources_across(tables, [str(self.new)], erase=True)

    def cut_over(self, *, divergent: bool = False) -> None:
        self.control.set_generation_state(self.enterprise.shadow_id, "ready")
        self.route_to_active()
        self.control.cutover(self.enterprise.tenant, allow_divergent_corpus=divergent)

    def route_to_active(self) -> None:
        """The runbook's step 6, and its rollback."""
        self.control.set_route(self.enterprise.tenant, self.enterprise.active_id, self.enterprise.shadow_id)

    def promote(self, command: str) -> None:
        """Serve the tenant from the shadow, which is ready and in the shadow slot already."""
        if command == "cutover":
            self.control.cutover(self.enterprise.tenant, allow_divergent_corpus=True)
        else:
            self.control.set_route(self.enterprise.tenant, self.enterprise.shadow_id, self.enterprise.active_id)


@pytest.fixture
def tenant(unprivileged_dsn: str, tmp_path: Path) -> Iterator[Tenant]:
    folder = tmp_path / "mem"
    folder.mkdir()
    enterprise = _Fixture(unprivileged_dsn, uuid.uuid4().hex[:10])
    try:
        with (
            enterprise.store(enterprise.active_id, enterprise.active_table) as active,
            enterprise.store(enterprise.shadow_id, enterprise.shadow_table) as shadow,
        ):
            yield Tenant(enterprise, folder, active, shadow)
    finally:
        enterprise.close()


def _state(store: PgVectorStore) -> State:
    graph = store.supersession_graph()
    return dict(graph.edges), dict(graph.held)


def _approve(store: PgVectorStore) -> None:
    claim, = store.held_supersessions()
    store.approve_supersession(claim, approved_by="the owner")


def _approval_times(store: PgVectorStore, source: Path) -> tuple[Any, ...]:
    return store.supersession_standing([str(source)])[str(source)].approved_at


def test_a_cutover_keeps_a_waiting_declaration_held(tenant: Tenant) -> None:
    tenant.index(tenant.active, "recall_index")
    tenant.index(tenant.shadow, "cli_index")
    assert (_state(tenant.active), _state(tenant.shadow)) == (HELD, IN_EFFECT)

    tenant.cut_over()

    assert _state(tenant.shadow) == HELD


def test_a_cutover_keeps_an_approval_and_its_time(tenant: Tenant) -> None:
    tenant.index(tenant.active, "recall_index")
    tenant.index(tenant.shadow, "recall_index")
    _approve(tenant.active)
    assert (_state(tenant.active), _state(tenant.shadow)) == (IN_EFFECT, HELD)
    approved = _approval_times(tenant.active, tenant.new)
    assert approved

    tenant.cut_over()

    assert _state(tenant.shadow) == IN_EFFECT
    assert _approval_times(tenant.shadow, tenant.new) == approved


def test_a_cutover_keeps_retired_what_a_forgotten_note_retired(tenant: Tenant) -> None:
    tenant.index(tenant.active, "cli_index")
    tenant.active.delete_sources([str(tenant.new)], erase=True)
    tenant.new.unlink()
    tenant.index(tenant.shadow, "cli_index")
    assert (_state(tenant.active), _state(tenant.shadow)) == (IN_EFFECT, NEITHER)

    tenant.cut_over()

    assert _state(tenant.shadow) == IN_EFFECT


def test_a_cutover_keeps_a_withdrawal(tenant: Tenant) -> None:
    """The shadow's older forget must not outlive the withdrawal made in the serving generation."""
    for store in (tenant.active, tenant.shadow):
        tenant.index(store, "cli_index")
        store.delete_sources([str(tenant.new)], erase=True)
    tenant.active.delete_sources([str(tenant.new)], withdraw=True)
    assert (_state(tenant.active), _state(tenant.shadow)) == (NEITHER, IN_EFFECT)

    tenant.cut_over()

    assert _state(tenant.shadow) == NEITHER


def test_a_declaration_nobody_approved_retires_nothing_once_its_note_is_forgotten(tenant: Tenant) -> None:
    """The forget leaves a record in the shadow alone, where the declaration was in effect.

    red_proofs.toml#supersession-carry-keeps-a-record-the-server-never-had
    """
    tenant.index(tenant.active, "recall_index")
    tenant.index(tenant.shadow, "cli_index")
    tenant.forget_from_both(tenant.active)
    assert (_state(tenant.active), _state(tenant.shadow)) == (NEITHER, IN_EFFECT)

    tenant.cut_over()

    assert _state(tenant.shadow) == NEITHER


def test_a_pruned_notes_hold_crosses_a_cutover(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-carry-drops-pruned-holds"""
    tenant.index(tenant.active, "recall_index")
    tenant.active.delete_sources([str(tenant.new)])
    tenant.new.unlink()
    tenant.index(tenant.shadow, "cli_index")

    tenant.cut_over()
    tenant.new.write_text(NEW, encoding="utf-8")
    tenant.index(tenant.shadow, "cli_index")

    assert _state(tenant.shadow) == HELD


def test_a_rollback_keeps_an_approval_given_since_the_cutover(tenant: Tenant) -> None:
    for store in (tenant.active, tenant.shadow):
        tenant.index(store, "recall_index")
    tenant.cut_over()
    _approve(tenant.shadow)
    assert (_state(tenant.shadow), _state(tenant.active)) == (IN_EFFECT, HELD)

    tenant.route_to_active()

    assert _state(tenant.active) == IN_EFFECT


def test_a_rollback_keeps_retired_what_was_forgotten_since_the_cutover(tenant: Tenant) -> None:
    for store in (tenant.active, tenant.shadow):
        tenant.index(store, "recall_index")
    tenant.cut_over()
    _approve(tenant.shadow)
    tenant.forget_from_both(tenant.shadow)
    assert (_state(tenant.shadow), _state(tenant.active)) == (IN_EFFECT, NEITHER)

    tenant.route_to_active()

    assert _state(tenant.active) == IN_EFFECT


def test_a_note_the_new_corpus_dropped_keeps_retired_what_it_retired(tenant: Tenant) -> None:
    """As the indexer's prune does for a note whose file is gone.

    red_proofs.toml#supersession-carry-forgets-a-dropped-note
    """
    tenant.index(tenant.active, "cli_index")
    tenant.new.unlink()
    tenant.index(tenant.shadow, "cli_index")

    tenant.cut_over(divergent=True)

    assert _state(tenant.shadow) == IN_EFFECT


def _shadow_archives_two_holds(tenant: Tenant) -> str:
    """The shadow pruned `new.md` with both its references on hold; returns that revision."""
    both = NEW.replace("old", "[old, older]")
    (tenant.folder / "older.md").write_text("The billing port is 5400.\n", encoding="utf-8")
    tenant.new.write_text(both, encoding="utf-8")
    tenant.index(tenant.shadow, "recall_index")
    tenant.shadow.delete_sources([str(tenant.new)])
    assert tenant.shadow.pruned_sources_for_erasure([str(tenant.new)])
    tenant.new.write_text(NEW, encoding="utf-8")
    return both


@pytest.mark.parametrize(
    ("served", "expected"),
    [
        ("declares-one", ({"old.md": "new.md"}, {"older.md": ("new.md",)})),
        ("declares-none-again", ({}, {"old.md": ("new.md",), "older.md": ("new.md",)})),
        ("pruned-one-on-hold", ({}, {"old.md": ("new.md",), "older.md": ("new.md",)})),
    ],
)
def test_a_hold_only_the_new_corpus_archived_crosses_a_cutover(
    tenant: Tenant, served: str, expected: State,
) -> None:
    """red_proofs.toml#supersession-carry-drops-an-unknown-archived-hold"""
    both = _shadow_archives_two_holds(tenant)
    tenant.index(tenant.active, "recall_index" if served == "pruned-one-on-hold" else "cli_index")
    if served != "declares-one":
        tenant.active.delete_sources([str(tenant.new)], erase=served == "declares-none-again")
    if served == "declares-none-again":
        tenant.index_undeclared(tenant.active)

    tenant.cut_over(divergent=True)
    tenant.new.write_text(both, encoding="utf-8")
    tenant.index(tenant.shadow, "cli_index")

    assert _state(tenant.shadow) == expected


def test_a_kept_archived_hold_keeps_every_name_an_erase_is_authorized_by(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-carry-forgets-an-archived-subject"""
    source, embedder = str(tenant.new), HashingEmbedder(dim=DIM)
    revisions = [
        {"file": "new.md", "security_policy_digest": "one", "supersedes_held": "older"},
        {"file": "private/new.md", "security_policy_digest": "two", "supersedes_held": "old"},
        {"file": "drafts/new.md", "security_policy_digest": "three"},
    ]
    chunks = [
        Chunk(id=f"chunk-{number}", source=source, text="The billing port is 5402.", metadata=metadata)
        for number, metadata in enumerate(revisions)
    ]
    tenant.new.unlink()
    tenant.index(tenant.shadow, "cli_index")
    tenant.shadow.upsert(chunks, [embedder.embed([chunk.text])[0] for chunk in chunks])
    tenant.shadow.delete_sources([source])
    subjects = {(source, row["file"], row["security_policy_digest"]) for row in revisions}
    assert set(tenant.shadow._erasure_subject_rows([source])) == subjects
    tenant.new.write_text(NEW, encoding="utf-8")
    tenant.index(tenant.active, "cli_index")

    tenant.cut_over(divergent=True)

    assert tenant.shadow.supersession_standing([source])[source].held == ("older",)
    assert set(tenant.shadow._erasure_subject_rows([source])) == subjects


@pytest.mark.parametrize("withdraw", [False, True], ids=["erased", "withdrawn"])
def test_a_note_erased_from_the_served_table_leaves_no_archived_hold(tenant: Tenant, withdraw: bool) -> None:
    """red_proofs.toml#supersession-carry-keeps-the-hold-of-an-erased-note"""
    _shadow_archives_two_holds(tenant)
    tenant.index(tenant.active, "cli_index")
    tenant.active.delete_sources([str(tenant.new)], withdraw=withdraw, erase=not withdraw)

    tenant.cut_over(divergent=True)

    assert tenant.shadow.pruned_sources_for_erasure([str(tenant.new)]) == {}


@pytest.mark.parametrize("command", ["cutover", "set-route"])
def test_a_dropped_note_indexed_again_without_its_line_retires_nothing(tenant: Tenant, command: str) -> None:
    """Its earlier forget left a record, which the served generation no longer applied.

    red_proofs.toml#supersession-carry-revives-the-record-of-a-returned-note
    """
    tenant.index(tenant.active, "cli_index")
    tenant.active.delete_sources([str(tenant.new)], erase=True)
    assert _state(tenant.active) == IN_EFFECT
    tenant.index_undeclared(tenant.active)
    tenant.new.unlink()
    tenant.index(tenant.shadow, "cli_index")
    assert (_state(tenant.active), _state(tenant.shadow)) == (NEITHER, NEITHER)

    if command == "cutover":
        tenant.cut_over(divergent=True)
    else:
        tenant.control.set_generation_state(tenant.enterprise.shadow_id, "ready")
        tenant.route_to_active()
        tenant.control.set_route(tenant.enterprise.tenant, tenant.enterprise.shadow_id, tenant.enterprise.active_id)

    assert _state(tenant.shadow) == NEITHER


def test_a_held_note_the_new_corpus_dropped_is_still_held_when_it_returns(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-carry-drops-pruned-holds"""
    tenant.index(tenant.active, "recall_index")
    tenant.new.unlink()
    tenant.index(tenant.shadow, "cli_index")

    tenant.cut_over(divergent=True)
    assert _state(tenant.shadow) == NEITHER
    tenant.new.write_text(NEW, encoding="utf-8")
    tenant.index(tenant.shadow, "cli_index")

    assert _state(tenant.shadow) == HELD


@pytest.mark.parametrize(("via", "expected"), [("recall_index", HELD), ("cli_index", IN_EFFECT)])
def test_a_note_only_the_new_corpus_has_keeps_its_own_standing(tenant: Tenant, via: str, expected: State) -> None:
    """red_proofs.toml#supersession-carry-releases-an-unknown-hold
    red_proofs.toml#supersession-carry-holds-an-unknown-declaration"""
    tenant.index(tenant.shadow, via)
    tenant.new.unlink()
    tenant.index(tenant.active, "cli_index")

    tenant.cut_over(divergent=True)

    assert _state(tenant.shadow) == expected


def test_a_reference_added_in_the_new_corpus_keeps_its_own_hold(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-carry-releases-an-added-reference"""
    (tenant.folder / "older.md").write_text("The billing port is 5400.\n", encoding="utf-8")
    tenant.index(tenant.active, "cli_index")
    tenant.new.write_text(NEW.replace("old", "[old, older]"), encoding="utf-8")
    tenant.index(tenant.shadow, "recall_index")

    tenant.cut_over(divergent=True)

    assert _state(tenant.shadow) == ({"old.md": "new.md"}, {"older.md": ("new.md",)})


def test_a_hold_outlives_a_promoted_revision_that_does_not_declare_it(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-carry-forgets-an-undeclared-reference"""
    tenant.index(tenant.active, "recall_index")
    tenant.index_undeclared(tenant.shadow)

    tenant.cut_over(divergent=True)
    assert (_state(tenant.shadow), tenant.shadow.held_supersessions()) == (NEITHER, [])
    tenant.index(tenant.shadow, "cli_index")

    assert _state(tenant.shadow) == HELD


@pytest.mark.parametrize("approved", [True, False])
def test_an_effective_reference_outlives_a_promoted_revision_that_does_not_declare_it(
    tenant: Tenant, approved: bool,
) -> None:
    """With the time it was approved, or none when `recall index` put it in effect.

    red_proofs.toml#supersession-carry-forgets-an-undeclared-reference
    """
    tenant.index(tenant.active, "recall_index" if approved else "cli_index")
    if approved:
        _approve(tenant.active)
    times = _approval_times(tenant.active, tenant.new)
    assert bool(times) == approved
    tenant.index_undeclared(tenant.shadow)

    tenant.cut_over(divergent=True)
    assert _state(tenant.shadow) == NEITHER
    tenant.index(tenant.shadow, "recall_index")

    assert _state(tenant.shadow) == IN_EFFECT
    assert _approval_times(tenant.shadow, tenant.new) == times


def test_an_undeclared_hold_and_approval_cross_two_route_changes(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-carry-forgets-a-carried-reference"""
    (tenant.folder / "older.md").write_text("The billing port is 5400.\n", encoding="utf-8")
    tenant.index(tenant.active, "recall_index")
    _approve(tenant.active)
    times = _approval_times(tenant.active, tenant.new)
    tenant.new.write_text(NEW.replace("old", "[old, older]"), encoding="utf-8")
    tenant.index(tenant.active, "recall_index")
    expected: State = ({"old.md": "new.md"}, {"older.md": ("new.md",)})
    assert _state(tenant.active) == expected

    tenant.index_undeclared(tenant.shadow)
    tenant.cut_over(divergent=True)
    tenant.index_undeclared(tenant.active)
    tenant.route_to_active()
    assert _state(tenant.active) == NEITHER
    tenant.index(tenant.active, "cli_index")

    assert _state(tenant.active) == expected
    assert _approval_times(tenant.active, tenant.new) == times


@pytest.mark.parametrize(
    ("declared", "remaining", "expected"),
    [
        (NEW, UNDECLARED, HELD),
        (
            NEW.replace("old", "[old, older]"), NEW.replace("old", "older"),
            ({"older.md": "new.md"}, {"old.md": ("new.md",)}),
        ),
    ],
    ids=["no-reference-left", "one-reference-left"],
)
def test_a_carried_approval_ends_when_the_served_note_drops_the_reference(
    tenant: Tenant, declared: str, remaining: str, expected: State,
) -> None:
    """red_proofs.toml#supersession-carry-keeps-an-ended-approval
    red_proofs.toml#supersession-carry-skips-a-note-that-declares-nothing"""
    (tenant.folder / "older.md").write_text("The billing port is 5400.\n", encoding="utf-8")
    tenant.new.write_text(declared, encoding="utf-8")
    tenant.index(tenant.active, "recall_index")
    _approve(tenant.active)
    tenant.index_undeclared(tenant.shadow)
    tenant.cut_over(divergent=True)
    tenant.control.set_route(tenant.enterprise.tenant, tenant.enterprise.active_id)
    tenant.new.write_text(remaining, encoding="utf-8")
    tenant.index(tenant.active, "recall_index")

    tenant.control.set_route(tenant.enterprise.tenant, tenant.enterprise.shadow_id)
    tenant.new.write_text(declared, encoding="utf-8")
    tenant.index(tenant.shadow, "recall_index")

    assert _state(tenant.shadow) == expected


def test_a_pruned_notes_hold_reaches_a_live_revision_that_does_not_declare_it(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-carry-forgets-an-undeclared-reference"""
    tenant.index(tenant.active, "recall_index")
    tenant.active.delete_sources([str(tenant.new)])
    tenant.index_undeclared(tenant.shadow)

    tenant.cut_over(divergent=True)
    tenant.index(tenant.shadow, "cli_index")

    assert _state(tenant.shadow) == HELD


def test_pruning_a_revision_that_does_not_declare_a_carried_hold_keeps_it(tenant: Tenant) -> None:
    """red_proofs.toml#supersession-prune-forgets-a-carried-hold"""
    tenant.index(tenant.active, "recall_index")
    tenant.index_undeclared(tenant.shadow)
    tenant.cut_over(divergent=True)

    tenant.shadow.delete_sources([str(tenant.new)])
    tenant.index(tenant.shadow, "cli_index")

    assert _state(tenant.shadow) == HELD


def test_leaving_a_generation_that_never_held_the_tenant_changes_nothing(tenant: Tenant) -> None:
    """A route pointed at an empty generation by mistake must not void the right one's records.

    red_proofs.toml#supersession-carry-starts-from-an-empty-generation
    """
    tenant.index(tenant.active, "cli_index")
    tenant.active.delete_sources([str(tenant.new)], erase=True)
    tenant.control.set_generation_state(tenant.enterprise.shadow_id, "ready")
    tenant.control.set_route(tenant.enterprise.tenant, tenant.enterprise.shadow_id)

    tenant.control.set_route(tenant.enterprise.tenant, tenant.enterprise.active_id)

    assert _state(tenant.active) == IN_EFFECT


class _ActsWhileEmbedding(HashingEmbedder):
    """Runs `action` once, inside the first embed call of an index run."""

    def __init__(self, action: Callable[[], None]) -> None:
        super().__init__(dim=DIM)
        self._action: Callable[[], None] | None = action

    def embed(self, texts: list[str]) -> list[list[float]]:
        action, self._action = self._action, None
        if action is not None:
            action()
        return super().embed(texts)


@pytest.fixture
def no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse a held index lock at the first try, whichever module asks for it."""
    wrapped: Any = single_writer
    monkeypatch.setitem(wrapped.__wrapped__.__kwdefaults__, "wait_seconds", 0.0)


def _busy_refusal(change_route: Callable[[], None]) -> str | None:
    """What the operator is told when an index lock stops `change_route`, or None if none does."""
    try:
        change_route()
    except ConcurrentIndex as busy:
        return str(busy)
    return None


@pytest.mark.parametrize("command", ["cutover", "set-route"])
def test_a_hold_survives_an_index_run_the_route_change_met(
    tenant: Tenant, no_wait: None, command: str,
) -> None:
    """The run read the promoted table's standing before the change and writes it back after.

    red_proofs.toml#route-change-takes-no-index-lock
    """
    tenant.index(tenant.active, "recall_index")
    tenant.index(tenant.shadow, "cli_index")
    tenant.control.set_generation_state(tenant.enterprise.shadow_id, "ready")
    tenant.route_to_active()
    tenant.new.write_text(NEW.replace("5402", "5403"), encoding="utf-8")
    refusals: list[str | None] = []

    def change_route() -> None:
        refusals.append(_busy_refusal(lambda: tenant.promote(command)))

    Indexer(tenant.shadow, _ActsWhileEmbedding(change_route), indexed_via="cli_index").index_path(tenant.folder)
    if refusals != [None]:
        tenant.promote(command)

    assert _state(tenant.shadow) == HELD
    assert len(refusals) == 1 and refusals[0] is not None


@pytest.mark.parametrize("command", ["cutover", "set-route"])
@pytest.mark.parametrize("busy", ["active", "shadow"])
def test_a_route_change_refuses_while_either_table_is_being_indexed(
    tenant: Tenant, no_wait: None, monkeypatch: pytest.MonkeyPatch, busy: str, command: str,
) -> None:
    """The refusal precedes the outbox lock, which a dual write run waits for inside its own lock.

    red_proofs.toml#route-change-locks-the-promoted-table-only
    red_proofs.toml#route-change-obeys-the-concurrent-index-escape
    red_proofs.toml#cutover-takes-the-outbox-lock-first
    red_proofs.toml#set-route-takes-the-outbox-lock-first
    """
    for store in (tenant.active, tenant.shadow):
        tenant.index(store, "cli_index")
    tenant.control.set_generation_state(tenant.enterprise.shadow_id, "ready")
    tenant.route_to_active()
    outbox_session = tenant.control._outbox_session
    outbox_locks: list[str] = []

    def recorded(tenant_id: str) -> AbstractContextManager[Any]:
        outbox_locks.append(tenant_id)
        return outbox_session(tenant_id)

    monkeypatch.setattr(tenant.control, "_outbox_session", recorded)
    monkeypatch.setenv(ENV_ALLOW_CONCURRENT, "1")
    store = getattr(tenant, busy)
    with single_writer(store, env={}) as taken:
        assert taken
        with pytest.raises(ConcurrentIndex) as refusal:
            tenant.promote(command)

    assert outbox_locks == []
    route = tenant.control.route(tenant.enterprise.tenant)
    assert route is not None and route.active.generation_id == tenant.enterprise.active_id
    message = str(refusal.value)
    assert "did not change" in message and store._table in message and "pid " in message
    assert ENV_ALLOW_CONCURRENT not in message


def test_an_index_run_stopped_by_a_route_change_is_told_so(
    tenant: Tenant, no_wait: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first line is all that `recall supersession approve` prints, so it must stand alone.

    red_proofs.toml#index-lock-refusal-assumes-an-index-run
    red_proofs.toml#route-change-names-itself-an-index-run
    """
    monkeypatch.delenv(ENV_ALLOW_CONCURRENT, raising=False)
    tenant.control.set_generation_state(tenant.enterprise.shadow_id, "ready")
    tenant.route_to_active()
    outbox_session = tenant.control._outbox_session
    refusals: list[str | None] = []

    def an_index_run_starts(tenant_id: str) -> AbstractContextManager[Any]:
        refusals.append(_busy_refusal(lambda: tenant.index(tenant.shadow, "cli_index")))
        return outbox_session(tenant_id)

    monkeypatch.setattr(tenant.control, "_outbox_session", an_index_run_starts)
    tenant.promote("set-route")

    refusal, = refusals
    assert refusal is not None
    first_line = refusal.partition("\n")[0]
    assert "route change" in first_line and first_line.endswith(".")
    assert "already indexing" not in refusal


def test_a_route_that_keeps_the_served_generation_waits_for_no_index_run(tenant: Tenant, no_wait: None) -> None:
    """Nor does a tenant's first route, which leaves no generation.

    red_proofs.toml#route-change-locks-an-unchanged-generation
    """
    with single_writer(tenant.active), single_writer(tenant.shadow):
        first = _busy_refusal(tenant.route_to_active)
        detach = _busy_refusal(
            lambda: tenant.control.set_route(tenant.enterprise.tenant, tenant.enterprise.active_id)
        )

    assert (first, detach) == (None, None)
    route = tenant.control.route(tenant.enterprise.tenant)
    assert route is not None and route.shadow is None


def test_a_route_leaves_a_generation_whose_table_is_gone_during_an_index_run(
    tenant: Tenant, no_wait: None,
) -> None:
    """Nothing can be carried, so there is nothing to wait for.

    red_proofs.toml#route-change-waits-with-nothing-to-carry
    """
    tenant.control.set_generation_state(tenant.enterprise.shadow_id, "ready")
    tenant.route_to_active()
    tenant.active.drop_table()

    with single_writer(tenant.shadow):
        assert _busy_refusal(lambda: tenant.promote("set-route")) is None

    route = tenant.control.route(tenant.enterprise.tenant)
    assert route is not None and route.active.generation_id == tenant.enterprise.shadow_id


@pytest.mark.parametrize("missing", ["outgoing", "incoming"])
def test_a_route_change_warns_when_a_missing_table_leaves_nothing_to_carry(
    tenant: Tenant, no_wait: None, missing: str, caplog: pytest.LogCaptureFixture,
) -> None:
    """The warning is the only sign that holds and approvals stayed behind.

    red_proofs.toml#route-change-hides-a-missing-table
    red_proofs.toml#route-change-misses-a-missing-incoming-table
    """
    enterprise = tenant.enterprise
    tenant.control.set_generation_state(enterprise.shadow_id, "ready")
    tenant.route_to_active()
    (tenant.active if missing == "outgoing" else tenant.shadow).drop_table()

    with caplog.at_level(logging.WARNING, logger="recall"):
        assert _busy_refusal(lambda: tenant.promote("set-route")) is None

    route = tenant.control.route(enterprise.tenant)
    assert route is not None and route.active.generation_id == enterprise.shadow_id
    names = (enterprise.tenant, enterprise.active_id, enterprise.shadow_id)
    warnings = [message for message in caplog.messages if all(repr(name) in message for name in names)]
    assert len(warnings) == 1, f"the route change did not warn once: {caplog.messages}"


def test_set_route_refuses_when_the_route_moved_before_it_was_locked(
    tenant: Tenant, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#set-route-trusts-the-route-it-chose-locks-by"""
    tenant.control.set_generation_state(tenant.enterprise.shadow_id, "ready")
    tenant.route_to_active()
    outbox_session = tenant.control._outbox_session

    def another_operator_first(tenant_id: str) -> AbstractContextManager[Any]:
        monkeypatch.setattr(tenant.control, "_outbox_session", outbox_session)
        tenant.promote("set-route")
        return outbox_session(tenant_id)

    monkeypatch.setattr(tenant.control, "_outbox_session", another_operator_first)
    with pytest.raises(RuntimeError, match="the tenant route changed"):
        tenant.route_to_active()

    route = tenant.control.route(tenant.enterprise.tenant)
    assert route is not None and route.active.generation_id == tenant.enterprise.shadow_id
