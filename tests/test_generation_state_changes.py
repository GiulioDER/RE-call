"""Each activation of a generation records what it changed in the state of the memos.

The comparison is tested on records alone; the event is tested through `promote` and `rollback` on
PostgreSQL, where it is written.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from recall.current_state import CurrentStateRecord
from recall.generation_state_changes import compare_states, content_id, source_id
from tests.test_absent_memo_facts import _corpus, manager  # noqa: F401 (a fixture pytest resolves by name)
from tests.test_stated_facts_postgres import body, promote


def _record(source: str, *, state: Any = "current", chunk: str = "c1", state_id: str = "s") -> CurrentStateRecord:
    return CurrentStateRecord(state_id=state_id, source=source, state=state, chunk_ids=(chunk,))


def test_each_memo_is_counted_once_under_what_happened_to_it() -> None:
    """A changed state wins over changed content, and an equal memo is not listed."""
    before = [_record("gone"), _record("same"), _record("edited"), _record("retired")]
    after = [
        _record("new"),
        _record("same", state_id="another generation"),
        _record("edited", chunk="c2"),
        _record("retired", state="superseded", chunk="c2"),
    ]
    out = compare_states(before, after)
    assert out["counts"] == {
        "added": 1, "removed": 1, "state_changed": 1, "content_changed": 1, "unchanged": 1,
    }
    listed = {
        change["source_id"]: (change["change"], change["state_before"], change["state_after"])
        for change in out["changes"]
    }
    assert listed == {
        source_id("gone"): ("removed", "current", None),
        source_id("new"): ("added", None, "current"),
        source_id("edited"): ("content_changed", "current", "current"),
        source_id("retired"): ("state_changed", "current", "superseded"),
    }


def test_a_content_id_changes_with_the_chunks_alone() -> None:
    assert content_id(_record("a", state_id="one")) == content_id(_record("a", state="expired"))
    assert content_id(_record("a")) != content_id(_record("a", chunk="c2"))


def test_an_event_lists_a_bounded_number_of_changes_and_counts_them_all() -> None:
    """Red proof: red_proofs.toml#state-changes-list-is-bounded."""
    out = compare_states([], [_record(f"m{n}") for n in range(5)], limit=2)
    assert len(out["changes"]) == 2
    assert out["changes_omitted"] == 3
    assert out["counts"]["added"] == 5


def _events(manager: Any) -> list[tuple[str, dict[str, Any]]]:  # noqa: F811 (the fixture's value)
    with manager._connect() as conn:
        rows = conn.execute(
            "SELECT generation_id, payload FROM recall_audit_events WHERE tenant_id = %s "
            "AND event_type = 'generation_state_changes' ORDER BY created_at",
            (manager.tenant_id,),
        ).fetchall()
    return [(str(generation), payload) for generation, payload in rows]


OLD = {
    "memory/door.md": body(text="The door code is secretword."),
    "memory/gate.md": body(text="The gate."),
    "memory/lamp.md": body(text="The lamp."),
    "docs/wall.md": body(text="The wall."),
}
NEW = {
    "memory/door.md": OLD["memory/door.md"],
    "memory/door2.md": body(text="The new door.", supersedes="memory/door.md"),
    "memory/gate.md": body(text="The gate, painted."),
    "docs/wall.md": OLD["docs/wall.md"],
}


def test_a_refresh_records_what_it_changed_without_names_or_text(manager: Any) -> None:  # noqa: F811 (the fixture)
    """Red proof: red_proofs.toml#promote-records-state-changes and
    red_proofs.toml#state-changes-name-no-source."""
    first = promote(manager, OLD, "corpus-v1")
    assert manager.last_state_changes == {
        "added": 4, "removed": 0, "state_changed": 0, "content_changed": 0, "unchanged": 0,
    }
    second = promote(manager, NEW, "corpus-v2")
    assert manager.last_state_changes == {
        "added": 1, "removed": 1, "state_changed": 1, "content_changed": 1, "unchanged": 1,
    }
    events = _events(manager)
    assert [generation for generation, _ in events] == [first, second]
    assert events[0][1]["previous_generation_id"] is None
    payload = events[1][1]
    assert payload["previous_generation_id"] == first
    assert payload["pipeline_changed"] is False
    [retired] = [c for c in payload["changes"] if c["change"] == "state_changed"]
    assert (retired["state_before"], retired["state_after"]) == ("current", "superseded")
    written = json.dumps(payload)
    assert not [word for word in ("door", "gate", "lamp", "secretword") if word in written], written


def test_a_memo_that_expired_since_the_last_activation_is_a_state_change(manager: Any) -> None:  # noqa: F811 (the fixture)
    """Red proof: red_proofs.toml#state-changes-read-the-outgoing-at-its-activation."""
    memos = {**OLD, "memory/pass.md": body(text="The pass.", valid_until="2020-06-30")}
    first = promote(manager, memos, "corpus-v1")
    with manager._connect() as conn:
        conn.execute(
            "UPDATE recall_generations SET activated_at = '2020-06-01T00:00:00Z' "
            "WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, first),
        )
    promote(manager, memos, "corpus-v2")
    payload = _events(manager)[-1][1]
    assert [(c["state_before"], c["state_after"]) for c in payload["changes"]] == [("current", "expired")]


def test_a_rollback_records_what_it_changed_back(manager: Any) -> None:  # noqa: F811 (the fixture)
    """Red proof: red_proofs.toml#rollback-records-state-changes."""
    first = promote(manager, OLD, "corpus-v1")
    second = promote(manager, NEW, "corpus-v2")
    assert manager.rollback() == first
    generation, payload = _events(manager)[-1]
    assert (generation, payload["previous_generation_id"]) == (first, second)
    assert payload["counts"]["added"] == 1 and payload["counts"]["removed"] == 1


def test_a_memo_added_in_a_new_folder_renames_no_other_memo(manager: Any) -> None:  # noqa: F811 (the fixture)
    """Every object of the first manifest is under `memory/`, so its paths omit that folder; the
    second manifest has an object outside it, so the same memos are then `memory/...`.

    Red proof: red_proofs.toml#state-changes-key-memos-by-uri."""
    memos = {
        "memory/a.md": body(text="A."),
        "memory/b.md": body(text="B.", supersedes="a.md"),
    }
    promote(manager, memos, "corpus-v1")
    promote(manager, {**memos, "docs/c.md": body(text="C.")}, "corpus-v2")
    assert manager.last_state_changes == {
        "added": 1, "removed": 0, "state_changed": 0, "content_changed": 0, "unchanged": 2,
    }


def test_a_longer_chain_of_successors_is_no_change_of_content(manager: Any) -> None:  # noqa: F811 (the fixture)
    """`door.md` stays superseded, now by a chain of two memos instead of one; only `door2.md`
    changes state.

    Red proof: red_proofs.toml#state-changes-content-is-not-what-others-say."""
    promote(manager, NEW, "corpus-v1")
    third = body(text="The newest door.", supersedes="memory/door2.md")
    promote(manager, {**NEW, "memory/door3.md": third}, "corpus-v2")
    assert manager.last_state_changes == {
        "added": 1, "removed": 0, "state_changed": 1, "content_changed": 0, "unchanged": 3,
    }


def test_another_pipeline_is_named_as_the_cause(manager: Any) -> None:  # noqa: F811 (the fixture)
    """Red proof: red_proofs.toml#state-changes-name-a-new-pipeline."""
    from tests.test_generations import _Embedder, _pipeline

    promote(manager, OLD, "corpus-v1")
    manifest, reader = _corpus(manager.tenant_id, OLD, "corpus-v2")
    generation = manager.create(manifest, _pipeline("model-b")).generation_id
    manager.build(generation, reader, _Embedder(1, "model-b"), lambda text: [text])
    manager.validate(generation)
    manager.promote(generation, unsafe_development=True)
    payload = _events(manager)[-1][1]
    assert payload["pipeline_changed"] is True
    assert payload["counts"]["content_changed"] == 4


def test_a_failed_comparison_leaves_the_activation_standing(
    manager: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811 (the fixture)
) -> None:
    """Red proof: red_proofs.toml#state-changes-failure-keeps-the-activation."""
    import recall.generation_state_changes as changes

    def broken(*_args: object) -> object:
        raise RuntimeError("cannot compare")

    monkeypatch.setattr(changes, "state_changes", broken)
    failure: RuntimeError | None = None
    try:
        promote(manager, OLD, "corpus-v1")
    except RuntimeError as exc:
        failure = exc
    assert failure is None, f"a failed comparison failed the promote: {failure}"
    assert manager.active_generation_id()
    assert manager.last_state_changes is None
    assert _events(manager) == []
