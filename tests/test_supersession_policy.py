"""Approving a held `supersedes:` declaration while a source policy is configured.

The command and the tool used to refuse under any policy, because their listing could not enforce
one, so a held declaration had no way out. They now list and approve what the policy lets the
caller read, and never mention the rest.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from recall.cli import main as cli_main
from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.lite.store import LiteStore
from recall.memory_lifecycle import resolve_served_reference, reviewable_supersessions
from recall.security_policy import SOURCE_POLICY_ENV, AccessContext, SourceRule, SourceSecurityPolicy
from recall.supersession import stored_supersession_graph
from recall.supersession_hold import HeldSupersession

from .conftest import TEST_DSN, requires_db
from .test_lite_mcp import lite_env  # noqa: F401  # lite_env is a fixture this file requests
from .test_supersession_hold import (
    _approve_through_dialog,
    staged_generation_upload,  # noqa: F401  # a fixture this file requests
)

DIM = 64
PURPOSES = frozenset({"retrieval", "indexing"})
#: Each claimant and what it replaces. `reader` may read `open/` only.
NOTES = {
    "open/old.md": "The billing port is 5401.\n",
    "open/new.md": "---\nsupersedes: open/old\n---\nThe billing port is 5402.\n",
    "secret/plan.md": "The launch is in May.\n",
    "secret/plan-two.md": "---\nsupersedes: secret/plan\n---\nThe launch is in June.\n",
    "open/early.md": "---\nsupersedes: secret/later\n---\nThe party is in July.\n",
    "open/reach.md": "---\nsupersedes: secret/plan\n---\nThe launch was cancelled.\n",
}


def _policy(*, redactions: tuple[str, ...] = (), root: str = "") -> SourceSecurityPolicy:
    return SourceSecurityPolicy((
        SourceRule(f"{root}open", purposes=PURPOSES, redactions=redactions),
        SourceRule(f"{root}secret", principals=frozenset({"operator"}), purposes=PURPOSES),
    ))


def _index(store: Any, folder: Path, notes: dict[str, str], policy: SourceSecurityPolicy) -> None:
    for name, text in notes.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    Indexer(
        store, HashingEmbedder(dim=DIM), indexed_via="recall_index", security_policy=policy,
        security_context=AccessContext("operator", store.tenant, purpose="indexing"),
    ).index_path(folder)


@pytest.fixture(params=["lite", pytest.param("postgres", marks=requires_db)])
def empty_store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    if request.param == "lite":
        with LiteStore(tmp_path / "store" / "memory.db", dim=DIM) as opened:
            yield opened
    else:
        yield request.getfixturevalue("make_store")(DIM)


@pytest.fixture
def store(empty_store: Any, tmp_path: Path) -> Any:
    """The notes above, each declaration held, on both stores."""
    _index(empty_store, tmp_path / "mem", NOTES, _policy())
    return empty_store


def _listed(store: Any, principal: str, policy: SourceSecurityPolicy) -> set[str]:
    claims = reviewable_supersessions(
        store, security_policy=policy, access_context=AccessContext(principal, store.tenant)
    )
    return {claim.file for claim in claims}


def test_a_caller_decides_only_what_the_policy_lets_them_read(store: Any) -> None:
    """Neither a note they may not read nor one that would retire such a note. `open/early.md` names
    a note that is not indexed, so nobody can say yet who may read it.

    red_proofs.toml#supersession-review-offers-an-unindexed-target
    red_proofs.toml#supersession-review-ignores-the-policy
    red_proofs.toml#supersession-review-retires-an-unreadable-memo
    """
    assert _listed(store, "operator", _policy()) == {"open/new.md", "secret/plan-two.md", "open/reach.md"}
    assert _listed(store, "reader", _policy()) == {"open/new.md"}


def test_the_references_are_read_only_when_something_is_held(
    empty_store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-review-reads-references-with-nothing-held"""
    reads: list[object] = []

    def recorded(store: Any) -> Any:
        reads.append(store)
        return stored_supersession_graph(store)

    monkeypatch.setattr("recall.memory_inspection.stored_supersession_graph", recorded)
    _index(empty_store, tmp_path / "mem", {"open/old.md": NOTES["open/old.md"]}, _policy())
    assert _listed(empty_store, "reader", _policy()) == set()
    assert reads == [], "the references were read with nothing held"

    _index(empty_store, tmp_path / "mem", {"open/new.md": NOTES["open/new.md"]}, _policy())
    assert _listed(empty_store, "reader", _policy()) == {"open/new.md"}
    assert len(reads) == 1


def test_a_reference_resolves_by_the_file_the_rules_name(store: Any) -> None:
    """The notes were indexed by absolute path, which no rule names.

    red_proofs.toml#reference-lookup-judges-a-memo-by-its-stored-source
    red_proofs.toml#reference-lookup-matches-unreadable-memos
    """
    assert all(Path(source).is_absolute() for source in store.source_raw_hashes())

    def ask(principal: str, reference: str) -> tuple[str, list[str]]:
        found = resolve_served_reference(
            store, reference, security_policy=_policy(), access_context=AccessContext(principal, store.tenant)
        )
        return found.status, [candidate.file for candidate in found.candidates]

    assert ask("operator", "secret/plan") == ("resolved", ["secret/plan.md"])
    assert ask("reader", "open/old") == ("resolved", ["open/old.md"])
    for reference in ("secret/plan", "plan"):
        assert ask("reader", reference) == ("dangling", []), "a memo the caller may not read was named"


#: `open/new.md` matches its target by path, the other two by name alone.
OPEN_NOTES = {
    "open/old.md": NOTES["open/old.md"],
    "open/new.md": NOTES["open/new.md"],
    "open/bare.md": "---\nsupersedes: old\n---\nThe billing port is 5403.\n",
    "open/stray.md": "---\nsupersedes: nowhere/old\n---\nThe billing port is 5404.\n",
}


def test_a_reference_by_name_alone_does_not_say_whether_an_unreadable_namesake_exists(
    empty_store: Any, tmp_path: Path,
) -> None:
    """At first nothing the `secret` rule covers is indexed, and the bare references are left out already.

    red_proofs.toml#supersession-review-judges-by-what-is-indexed
    red_proofs.toml#supersession-review-tells-of-an-unreadable-namesake
    red_proofs.toml#supersession-review-trusts-any-folder-in-a-reference
    """
    _index(empty_store, tmp_path / "mem", OPEN_NOTES, _policy())
    assert _listed(empty_store, "reader", _policy()) == {"open/new.md"}

    _index(empty_store, tmp_path / "mem", {"secret/old.md": "The vault port is 5405.\n"}, _policy())
    assert _listed(empty_store, "reader", _policy()) == {"open/new.md"}
    assert _listed(empty_store, "operator", _policy()) == {"open/new.md", "open/bare.md", "open/stray.md"}


def test_a_memo_no_rule_covers_any_more_is_not_retired_by_name(empty_store: Any, tmp_path: Path) -> None:
    """red_proofs.toml#supersession-review-retires-an-unreadable-memo"""
    _index(empty_store, tmp_path / "earlier", {"secret/old.md": "The vault port is 5405.\n"}, _policy())
    open_only = SourceSecurityPolicy((SourceRule("open", purposes=PURPOSES),))
    _index(empty_store, tmp_path / "mem", OPEN_NOTES, open_only)

    assert _listed(empty_store, "reader", open_only) == {"open/new.md"}


def test_a_note_indexed_under_another_policy_is_not_listed(store: Any) -> None:
    """Its stored text was not redacted by the rules in force now.

    red_proofs.toml#supersession-review-accepts-a-stale-policy
    """
    assert _listed(store, "operator", _policy(redactions=("secret",))) == set()


@requires_db
def test_a_rebuild_under_an_edited_policy_is_listed_once_promoted(
    staged_generation_upload: tuple[str, Callable[..., None]],  # noqa: F811  # the fixture imported above
) -> None:
    """While the rebuild is READY, one claim has rows stored under both policies.

    red_proofs.toml#supersession-review-accepts-one-readable-row
    red_proofs.toml#supersession-review-keeps-one-row-per-claim
    """
    from recall.application.generation_build import BuildRequest, pipeline_for
    from recall.embeddings import embedder_artifact_digest
    from recall.generation_lifecycle import GenerationState
    from recall.generation_store import GenerationStore
    from recall.generations import GenerationManager
    from recall.manifest_readers import ExtractingLocalObjectReader

    tenant, upload = staged_generation_upload
    root = f"uploads/{tenant}/notes/"
    names = ("open/old", "open/new", "secret/plan", "secret/plan-two")
    upload(**{name: NOTES[f"{name}.md"].replace("supersedes: ", f"supersedes: {root}") for name in names})
    manager, embedder = GenerationManager(TEST_DSN, tenant), HashingEmbedder(dim=DIM)
    request = BuildRequest(artifact_digest=embedder_artifact_digest(embedder), unverified=True, commit_root=None)
    chunker, pipeline = pipeline_for(embedder, request)
    index_root = Path(os.environ["RECALL_INDEX_ROOT"])

    def rebuild(policy: SourceSecurityPolicy, version: str) -> str:
        manifest = replace(manager.active_manifest(), corpus_version=version)
        generation_id = manager.create(manifest, pipeline, allow_unverified=True).generation_id
        manager.build(
            generation_id, ExtractingLocalObjectReader((index_root,)), embedder, chunker, security_policy=policy,
            security_context=AccessContext("operator", tenant, purpose="indexing"), policy_source_root=index_root,
        )
        assert manager.validate(generation_id).state is GenerationState.READY
        return generation_id

    def listed(principal: str, policy: SourceSecurityPolicy) -> set[str]:
        with GenerationStore(TEST_DSN, DIM, tenant=tenant) as store:
            return {file.removeprefix(root) for file in _listed(store, principal, policy)}

    first, edited = _policy(root=root), _policy(root=root, redactions=("secret",))
    manager.promote(rebuild(first, "first-policy"), unsafe_development=True)
    assert listed("operator", first) == {"open/new.md", "secret/plan-two.md"}
    assert listed("reader", first) == {"open/new.md"}
    assert listed("operator", edited) == set(), "listed before any rebuild under the edited policy"

    ready = rebuild(edited, "edited-policy")
    assert (listed("operator", edited), listed("operator", first)) == (set(), set()), "listed before promotion"

    manager.promote(ready, unsafe_development=True)
    assert listed("operator", edited) == {"open/new.md", "secret/plan-two.md"}
    assert listed("reader", edited) == {"open/new.md"}


def test_a_context_for_another_tenant_is_refused(store: Any) -> None:
    with pytest.raises(PermissionError, match="tenant"):
        reviewable_supersessions(
            store, security_policy=_policy(), access_context=AccessContext("operator", "someone-else")
        )


@pytest.fixture
def policy_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    rules = [
        {"prefix": "open", "classification": "internal", "principals": [], "purposes": sorted(PURPOSES),
         "redactions": [], "allow_egress": False},
        {"prefix": "secret", "classification": "internal", "principals": ["operator"], "purposes": sorted(PURPOSES),
         "redactions": [], "allow_egress": False},
    ]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
    monkeypatch.setenv(SOURCE_POLICY_ENV, str(path))
    monkeypatch.setattr("recall.cli._DOTENV_ERROR", None)
    return path


def _supersession(database: Path, *arguments: str) -> None:
    cli_main(["--dsn", f"sqlite:///{database.as_posix()}", "supersession", *arguments])


def test_the_command_lists_and_approves_under_a_policy(
    policy_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#supersession-cli-lists-past-the-policy
    red_proofs.toml#supersession-cli-approves-past-the-policy"""
    from recall.security_policy import load_source_policy

    database = tmp_path / "store" / "memory.db"
    policy = load_source_policy()
    assert policy is not None
    with LiteStore(database, dim=DIM) as opened:
        tenant = opened.tenant
        _index(opened, tmp_path / "mem", NOTES, policy)

    monkeypatch.setenv("RECALL_PRINCIPAL", "reader")
    _supersession(database, "list")
    listing = capsys.readouterr().out
    assert "open/new.md claims to replace" in listing
    assert "secret" not in listing, "the listing named a note the policy denies this operator"

    refusal = ""
    try:
        _supersession(database, "approve", "secret/plan-two.md")
    except SystemExit as exc:
        refusal = str(exc)
    assert "holds no declaration that waits" in refusal
    revision = re.search(r"revision=(\S+)", listing)
    assert revision is not None
    _supersession(database, "approve", "open/new.md", "--revision", revision[1])
    with LiteStore(database, dim=DIM, tenant=tenant) as opened:
        assert dict(opened.supersession_graph().edges) == {"open/old.md": "open/new.md"}


NAMED_PLAN = {
    "open/plan.md": "The picnic is in May.\n",
    "open/exact.md": "---\nsupersedes: open/plan\n---\nThe picnic is in June.\n",
    "open/bare.md": "---\nsupersedes: plan\n---\nThe picnic is in July.\n",
    "open/stray.md": "---\nsupersedes: nowhere/plan\n---\nThe picnic is in August.\n",
}


def _index_plans(tmp_path: Path, notes: dict[str, str]) -> Path:
    from recall.security_policy import load_source_policy

    policy = load_source_policy()
    assert policy is not None
    database = tmp_path / "store" / "memory.db"
    with LiteStore(database, dim=DIM) as opened:
        _index(opened, tmp_path / "mem", notes, policy)
    return database


def test_the_listing_is_the_same_with_and_without_an_unreadable_namesake(
    policy_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#supersession-review-judges-by-what-is-indexed
    red_proofs.toml#supersession-review-tells-of-an-unreadable-namesake
    red_proofs.toml#supersession-review-trusts-any-folder-in-a-reference"""
    monkeypatch.setenv("RECALL_PRINCIPAL", "reader")
    database = _index_plans(tmp_path, NAMED_PLAN)
    capsys.readouterr()
    _supersession(database, "list")
    listing = capsys.readouterr().out

    _index_plans(tmp_path, {"secret/plan.md": NOTES["secret/plan.md"]})
    capsys.readouterr()
    _supersession(database, "list")

    assert capsys.readouterr().out == listing
    assert "open/exact.md claims to replace" in listing


def test_the_listing_offers_a_bare_reference_to_whoever_reads_every_source(
    policy_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#supersession-review-never-offers-a-bare-name"""
    database = _index_plans(tmp_path, {**NAMED_PLAN, "secret/plan.md": NOTES["secret/plan.md"]})
    monkeypatch.setenv("RECALL_PRINCIPAL", "operator")
    capsys.readouterr()

    _supersession(database, "list")

    listing = capsys.readouterr().out
    assert all(f"open/{name}.md claims to replace" in listing for name in ("exact", "bare", "stray")), listing


class _RecordedEnvironment(dict[str, str]):
    """An empty environment that remembers which settings were asked for."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: set[str] = set()

    def get(self, key: str, default: Any = None) -> Any:
        self.asked.add(key)
        return super().get(key, default)


def test_the_notice_names_every_setting_that_decides_what_the_operator_may_read(
    policy_env: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#supersession-cli-notice-omits-the-egress-setting"""
    from recall.security_policy import access_context_from_environment

    environment = _RecordedEnvironment()
    access_context_from_environment("default", environment)
    assert environment.asked, "no setting was recorded, so the notice was not checked"
    database = _index_plans(tmp_path, {"open/old.md": NOTES["open/old.md"]})
    capsys.readouterr()

    _supersession(database, "list")

    notice = capsys.readouterr().out
    unnamed = {name for name in environment.asked if name not in notice}
    assert unnamed == set(), f"the notice leaves out {sorted(unnamed)}"


@pytest.mark.parametrize(("arguments", "answer"), [
    (("--all",), "No supersession declarations wait for approval."),
    (("secret/plan-two.md",), "holds no declaration that waits"),
    (("open/new.md", "--revision", "unknown"), "that revision does not wait for this source"),
], ids=["all", "source", "revision"])
def test_approve_says_that_a_policy_limits_what_it_considers(
    policy_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...], answer: str,
) -> None:
    """The answer is the same whether or not a declaration the operator may not read is held.

    red_proofs.toml#supersession-cli-approve-omits-the-policy-notice
    """
    readable = ["open/old.md", "open/new.md"] if "--revision" in arguments else ["open/old.md"]
    hidden = ["secret/plan.md", "secret/plan-two.md"]
    monkeypatch.setenv("RECALL_PRINCIPAL", "reader")
    database = _index_plans(tmp_path, {name: NOTES[name] for name in readable})

    def approve() -> str:
        capsys.readouterr()
        refusal = ""
        try:
            _supersession(database, "approve", *arguments)
        except SystemExit as exc:
            refusal = str(exc)
        return capsys.readouterr().out + refusal

    nothing_hidden = approve()
    with monkeypatch.context() as without_policy:
        without_policy.delenv(SOURCE_POLICY_ENV)
        unlimited = approve()
    _index_plans(tmp_path, {name: NOTES[name] for name in hidden})
    with LiteStore(database, dim=DIM) as opened:
        assert "secret/plan-two.md" in {claim.file for claim in opened.held_supersessions()}

    assert approve() == nothing_hidden, "the answer tells of a declaration the operator may not read"
    assert answer in nothing_hidden and answer in unlimited
    assert "A source policy is configured" not in unlimited
    assert (
        "A source policy is configured, so only declarations this operator may decide on are considered; "
        "`recall supersession list` names the settings."
    ) in nothing_hidden


@pytest.mark.parametrize("command", ["list", "approve"])
@pytest.mark.parametrize("broken", ["policy-file", "RECALL_CLEARANCE", "RECALL_EGRESS_ALLOWED"])
def test_the_command_refuses_when_it_cannot_tell_what_the_operator_may_read(
    policy_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    broken: str, command: str,
) -> None:
    """red_proofs.toml#supersession-cli-ignores-an-invalid-access-setting
    red_proofs.toml#supersession-cli-refusal-omits-the-access-settings
    red_proofs.toml#supersession-cli-runs-without-the-policy"""
    database = _index_plans(tmp_path, NOTES)
    with LiteStore(database, dim=DIM) as opened:
        before = opened.held_supersessions()
    claim, = (held for held in before if held.file == "secret/plan-two.md")
    assert claim.revision
    monkeypatch.setenv("RECALL_PRINCIPAL", "operator")
    if broken == "policy-file":
        policy_env.write_text("{", encoding="utf-8")
    else:
        monkeypatch.setenv(broken, "invalid")
    capsys.readouterr()

    refusal = None
    try:
        _supersession(database, command, *(
            [claim.source, "--revision", claim.revision] if command == "approve" else []
        ))
    except SystemExit as exc:
        refusal = exc.code

    with LiteStore(database, dim=DIM) as opened:
        assert (capsys.readouterr().out, opened.supersession_graph().edges, opened.held_supersessions()) == (
            "", {}, before
        ), "the command listed or approved a declaration without its policy"
    assert isinstance(refusal, str) and refusal
    if broken != "policy-file":
        assert broken in refusal, "the refusal does not name the setting to correct"


def _ask(env: dict[str, str], source: str) -> tuple[dict[str, Any], list[str]]:
    """The tool's answer, a refusal included, when the person says yes to every dialog."""
    from recall_mcp.server_memory_admin import SupersessionApproval

    async def index(call: Any) -> None:
        await call("recall_index", path=env["RECALL_INDEX_ROOT"])

    yes = SimpleNamespace(action="accept", data=SupersessionApproval(approve=True))
    try:
        return _approve_through_dialog(env, source, yes, before=index)
    except ToolError as refusal:
        return json.loads(str(refusal)), []


@pytest.fixture
def served(policy_env: Path, lite_env: dict[str, str]) -> dict[str, str]:  # noqa: F811  # the fixture imported above
    """A lite server's environment: the `open/` notes under its index root, and the policy."""
    for name in ("open/old.md", "open/new.md"):
        note = Path(lite_env["RECALL_INDEX_ROOT"]) / name
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(NOTES[name], encoding="utf-8")
    return {**lite_env, SOURCE_POLICY_ENV: str(policy_env)}


def test_the_dialog_opens_under_a_policy(served: dict[str, str]) -> None:
    """red_proofs.toml#supersession-dialog-refuses-under-a-policy"""
    out, asked = _ask(served, "open/new.md")

    assert out.get("decision") == "approved", out
    assert len(asked) == 1 and "The billing port is 5402." in asked[0]


@pytest.mark.parametrize(("dialogs", "decision"), [(False, "not_asked"), (True, "not_approved")])
def test_the_handoff_names_the_settings_the_command_judges_its_caller_by(
    served: dict[str, str], monkeypatch: pytest.MonkeyPatch, dialogs: bool, decision: str,
) -> None:
    """red_proofs.toml#supersession-handoff-omits-the-policy-settings
    red_proofs.toml#supersession-handoff-names-the-server-caller
    red_proofs.toml#supersession-handoff-notes-a-policy-nobody-set"""
    from recall.security_policy import access_context_from_environment

    async def index(call: Any) -> None:
        await call("recall_index", path=served["RECALL_INDEX_ROOT"])

    def handed_off(env: dict[str, str]) -> dict[str, Any]:
        no = SimpleNamespace(action="decline", data=None)
        return _approve_through_dialog(env, "open/new.md", no, dialogs=dialogs, before=index)[0]

    environment = _RecordedEnvironment()
    access_context_from_environment("default", environment)
    under_policy = handed_off(served)
    monkeypatch.delenv(SOURCE_POLICY_ENV)
    without_policy = handed_off({name: value for name, value in served.items() if name != SOURCE_POLICY_ENV})

    assert (under_policy["decision"], without_policy["decision"]) == (decision, decision)
    note = under_policy.get("operator_note", "")
    unnamed = {name for name in (SOURCE_POLICY_ENV, *environment.asked) if name not in note}
    assert unnamed == set(), f"the handoff leaves out {sorted(unnamed)}"
    assert "for this command only" in note, "the handoff does not limit the egress setting to the command"
    assert "local" not in note, "the handoff names the principal the server judged"
    assert "operator_note" not in without_policy


def test_the_dialog_never_opens_on_a_claim_about_a_note_the_caller_may_not_read(
    served: dict[str, str], policy_env: Path,
) -> None:
    """The refusal is the one for a note that declares nothing.

    red_proofs.toml#supersession-dialog-names-past-the-policy
    """
    rules = json.loads(policy_env.read_text(encoding="utf-8"))["rules"]
    rules.append({**rules[0], "prefix": "sealed", "purposes": ["indexing"]})
    policy_env.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
    root = Path(served["RECALL_INDEX_ROOT"])
    (root / "sealed").mkdir()
    (root / "sealed/plan.md").write_text(NOTES["secret/plan.md"], encoding="utf-8")
    (root / "open/reach.md").write_text(NOTES["open/reach.md"].replace("secret", "sealed"), encoding="utf-8")

    out, asked = _ask(served, "open/reach.md")

    assert (out.get("error"), asked) == ("no_held_supersession", [])


def test_the_dialog_quotes_only_text_indexed_under_the_policy() -> None:
    """An older generation can hold the revision as it was before a redaction rule.

    red_proofs.toml#supersession-dialog-quotes-a-stale-policy-text
    """
    from recall_mcp.server_memory_admin import _approval_question

    policy = _policy()
    row = {"file": "open/new.md", "content_hash": "r1"}
    store: Any = SimpleNamespace(texts_for_sources=lambda _sources: [
        ("the launch code is 1234", {**row, "security_policy_digest": "an earlier policy"}),
        ("the launch code is [redacted]", {**row, "security_policy_digest": policy.digest}),
    ])
    claim = HeldSupersession("/mem/open/new.md", "open/new.md", ("open/old",), "r1")

    question = _approval_question(store, claim, policy, AccessContext("reader", "default"))

    assert "[redacted]" in question and "1234" not in question
