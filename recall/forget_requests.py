"""Honour a user's request, made inside a conversation being stored, to forget something.

`scan_conversation` reads the user's own messages, hides the memories a request names
(`recall.hidden_sources`) and records it for a person, who erases them with `confirm_request` or
shows them again with `dismiss_request`. Nothing here erases by itself and nothing expires into an
erasure. A record holds names, counts and times, never the words of the request.

A request reaches memories stored before it, in the store's own tenant. What cannot be told with
certainty is never hidden: it is recorded for a person to decide.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from recall._env import runtime_environment, tenant_retrieval_environment, truthy
from recall.errors import RecallError
from recall.hidden_sources import including_hidden, only_hidden
from recall.memory_lifecycle_results import erasure_complete
from recall.security_policy import load_source_policy
from recall.trust import trusted_search
from recall.trust_policy import TrustRefusal
from recall.types import parse_iso_time
from recall_rules.forget_requests import (
    CLOSED_SUFFIX,
    ENABLE_VARIABLE as ENABLE_VARIABLE,
    FORGET_REQUEST_CLOSED_EVENT,
    FORGET_REQUEST_EVENT,
    DetectedRequest,
    content_words,
    detect,
)

if TYPE_CHECKING:
    from recall.application.models import ForgetResult
    from recall.control_plane import ControlPlane
    from recall.embeddings import Embedder
    from recall.store import PgVectorStore
    from recall.types import TrustedHit

NOTE_VARIABLE = "RECALL_FORGET_REQUESTS_NOTE"

#: Messages of one call that are read, and requests acted on: each request is one search.
MAX_MESSAGES = 2_000
MAX_REQUESTS_PER_CALL = 50
#: Requests of one tenant that may wait for a person. Over it a request is reported, not recorded.
MAX_OPEN_REQUESTS = 500
#: A request that matches more memories than this hides none of them.
MAX_HIDDEN_PER_REQUEST = 5
MAX_NAME_CHARS = 1_000
_SEARCH_DEPTH = 50
_EXCERPT_CHARS = 400

NOTE = " NOTE: The user asked to forget something related to this question. Do not use it or guess it."

State = Literal["hidden", "ask", "unclear", "no_match", "decided", "unavailable", "over_limit"]


class ForgetRequestError(ValueError, RecallError):
    """A call this module refuses: bad input, an unknown or decided request, or a source policy."""


@dataclass(frozen=True)
class Message:
    """One message of a conversation. `source` is the name it is stored under; only a `role` of
    exactly `user` can make a request. `time` is when it was said."""

    role: str
    text: str
    source: str
    session: str | None = None
    time: datetime | None = None


@dataclass(frozen=True)
class Outcome:
    """What one request led to. `id` is None when nothing was recorded."""

    state: State
    id: str | None = None
    hidden: tuple[str, ...] = ()
    #: Memories that may be meant and are still served, for a person to choose from.
    asked: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScanReport:
    enabled: bool
    outcomes: tuple[Outcome, ...] = ()
    messages_unread: int = 0
    chars_unread: int = 0
    requests_unread: int = 0


@dataclass(frozen=True)
class ForgetRequest:
    """One recorded request. `source` is the message it was made in, and `position` its place among
    that message's requests. `decision` is None while it waits for a person."""

    id: str
    created_at: str
    state: State
    source: str
    session: str | None
    position: int
    hidden: tuple[str, ...]
    asked: tuple[str, ...]
    decision: str | None = None


@dataclass(frozen=True)
class ReviewedMemory:
    source: str
    excerpt: str
    hidden: bool
    #: How much of the memory the excerpt leaves out. An erasure takes all of it.
    unshown_chars: int
    #: Of the whole text, to tell whether it is still what the person saw. Never stored.
    digest: str = field(repr=False)


@dataclass(frozen=True)
class Review:
    """What a person decides on. `message` is how the user's own message begins. `added` holds
    matches found now that the request does not name; None when that was not looked for, or could
    not be."""

    request: ForgetRequest
    message: str
    memories: tuple[ReviewedMemory, ...]
    added: tuple[str, ...] | None


def forget_requests_enabled(env: Mapping[str, str] | None = None) -> bool:
    return truthy((runtime_environment() if env is None else env).get(ENABLE_VARIABLE))


def _refuse_source_policy() -> None:
    if load_source_policy() is not None:
        raise ForgetRequestError("forget requests cannot enforce a source policy, and one is configured")


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_NAME_CHARS:
        raise ForgetRequestError(f"{label} must be a non-empty string of at most {MAX_NAME_CHARS} characters")
    return value


def message_from_mapping(raw: object) -> Message:
    """A message as JSON carries it: role, text, source, and optionally session and an ISO time."""
    if not isinstance(raw, dict):
        raise ForgetRequestError("each message must be an object with role, text and source")
    role, text, session = raw.get("role"), raw.get("text"), raw.get("session")
    if not isinstance(text, str):
        raise ForgetRequestError("text must be a string")
    try:
        time = parse_iso_time(raw.get("time"))
    except (TypeError, ValueError):
        raise ForgetRequestError("time must be an ISO 8601 timestamp") from None
    return Message(
        role=role if isinstance(role, str) else "",
        text=text,
        source=_name(raw.get("source"), "source"),
        session=None if session is None else _name(session, "session"),
        time=time,
    )


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _scope(store: Any) -> str:
    return str(getattr(store, "record_scope", ""))


@dataclass(frozen=True)
class _Found:
    """One request, the message it is in, and its place there."""

    index: int
    message: Message
    #: Which of the messages stored under the same source this is.
    occurrence: int
    position: int
    request: DetectedRequest

    def id(self, store: PgVectorStore) -> str:
        """The same each time a conversation is scanned, so a decided request stays decided. The
        text is left out: a digest of it would outlive the erasure and could be guessed."""
        said = _utc(self.message.time).isoformat() if self.message.time else self.occurrence
        key = json.dumps([_scope(store), self.message.session, self.message.source, said, self.position])
        return "fr_" + hashlib.sha256(key.encode()).hexdigest()[:32]


def _matches(store: PgVectorStore, embedder: Embedder, target: str) -> dict[str, TrustedHit]:
    """The memories search finds for `target` above the certified trust cutoff that name what it
    names, by source. Raises `TrustRefusal` without one, whatever RECALL_TRUST_MODE says: a cutoff
    nobody certified must not decide what is hidden."""
    words = content_words(target)
    result = trusted_search(
        store, embedder, target, k=_SEARCH_DEPTH, candidate_k=_SEARCH_DEPTH,
        env=tenant_retrieval_environment(runtime_environment(), store.tenant),
    )
    cutoff = result.score_threshold
    if cutoff is None:
        return {}
    found: dict[str, TrustedHit] = {}
    for hit in result.hits:
        # Judged by score and not by verdict: a superseded or expired memory holds the detail too.
        if hit.cosine >= cutoff and words <= content_words(hit.chunk.text):
            found.setdefault(hit.chunk.source, hit)
    return found


def _stored_at(hit: TrustedHit) -> datetime | None:
    return hit.provenance.first_indexed_at or hit.provenance.indexed_at


class _Conversation:
    """Where each source first and last speaks in the messages of one call, and in which session."""

    def __init__(self, messages: Sequence[Message], stored: frozenset[str]) -> None:
        self.stored = stored
        self.first: dict[str, int] = {}
        self.last: dict[str, int] = {}
        self.session: dict[str, str | None] = {}
        for index, message in enumerate(messages):
            self.first.setdefault(message.source, index)
            self.last[message.source] = index
            self.session[message.source] = message.session

    def stored_before(self, source: str, hit: TrustedHit, found: _Found, said: datetime | None) -> bool | None:
        """Whether this memory came before the request made at `said`; None when nothing tells."""
        if source in self.first:
            return self.first[source] < found.index
        stored = _stored_at(hit)
        if said is None or stored is None or _utc(stored) == _utc(said):
            return None  # one indexing run gives everything it stores the same time
        return _utc(stored) < _utc(said)

    def decide(self, matches: dict[str, TrustedHit], found: _Found) -> Outcome:
        """What a clear request hides, and what it only asks about."""
        own = found.message.source
        said = found.message.time or (_stored_at(matches[own]) if own in matches else None)
        order = {
            source: self.stored_before(source, hit, found, said) for source, hit in matches.items() if source != own
        }
        before = [source for source, earlier in order.items() if earlier is not False]
        if not before:
            return Outcome("no_match")
        one_word = len(content_words(found.request.target)) == 1
        sure = [
            source for source in before
            # A source that also holds a later message was partly said again after the request.
            if order[source] and self.last.get(source, -1) < found.index
            and (not one_word or (source in self.first and self.session[source] == found.message.session))
        ]
        if not sure or len(sure) > MAX_HIDDEN_PER_REQUEST:
            return Outcome("ask", asked=tuple(before))
        asked = tuple(source for source in before if source not in sure)
        # The request repeats the detail it asks to forget, so its own message goes with it.
        if own not in self.stored:
            return Outcome("hidden", hidden=tuple(sure), asked=asked)
        if self.last[own] == found.index:
            return Outcome("hidden", hidden=(*sure, own), asked=asked)
        return Outcome("hidden", hidden=tuple(sure), asked=(*asked, own))


def _detected(messages: Sequence[Message]) -> tuple[list[_Found], int, int]:
    """Every request the user made, with the characters and the requests that were not read."""
    found: list[_Found] = []
    seen: dict[str, int] = {}
    chars = dropped = 0
    for index, message in enumerate(messages):
        occurrence = seen.get(message.source, 0)
        seen[message.source] = occurrence + 1
        if message.role != "user":
            continue
        detection = detect(message.text)
        chars += detection.unread_chars
        dropped += detection.dropped
        found += [
            _Found(index, message, occurrence, position, request)
            for position, request in enumerate(detection.requests)
        ]
    return found, chars, dropped


def _record(store: PgVectorStore, request_id: str, outcome: Outcome, found: _Found) -> Outcome:
    store.append_audit_event(
        FORGET_REQUEST_EVENT,
        {
            "scope": _scope(store), "state": outcome.state, "source": found.message.source,
            "session": found.message.session, "position": found.position,
            "hidden": list(outcome.hidden), "asked": list(outcome.asked),
        },
        actor="forget-requests",
        event_id=request_id,
    )
    return replace(outcome, id=request_id)


def _as_stored(store: PgVectorStore, messages: Sequence[Message]) -> tuple[list[Message], frozenset[str]]:
    """The messages under the name the store keeps each by, since a search hit shows its file name,
    and those names. A message whose name fits no memory, or several, keeps the name it came with."""
    names = store.sources_for_identifiers(list(dict.fromkeys(message.source for message in messages)))
    one = {name: sources[0] for name, sources in names.items() if len(sources) == 1}
    return [replace(message, source=one.get(message.source, message.source)) for message in messages], frozenset(one.values())


def scan_conversation(
    store: PgVectorStore,
    embedder: Embedder,
    messages: Sequence[Message],
    *,
    record: bool = True,
    env: Mapping[str, str] | None = None,
) -> ScanReport:
    """Find the user's forget requests in `messages`, oldest first, and hide what each one names.

    Call it after the conversation is stored. Does nothing unless `RECALL_FORGET_REQUESTS` is on.
    Scanning the same messages again changes nothing. When several messages share one `source`,
    pass them all or give each its `time`, which is what tells two requests apart. With
    `record=False` nothing is hidden or recorded, and the report says what would be.
    """
    if not forget_requests_enabled(env):
        return ScanReport(enabled=False)
    _refuse_source_policy()
    for message in messages:
        _name(message.source, "source")
        if message.session is not None:
            _name(message.session, "session")
    read = messages[:MAX_MESSAGES]
    detected, chars, dropped = _detected(read)
    messages, stored = _as_stored(store, messages)
    # The id is made of the name the caller gave: once the message is erased, the store has no other.
    acting = {
        found.id(store): replace(found, message=messages[found.index]) for found in detected[:MAX_REQUESTS_PER_CALL]
    }
    outcomes: list[Outcome] = []
    if acting:
        places = _Conversation(messages, stored)
        known = {request.id: request for request in _requests(store, list(acting))}
        waiting = len(_requests(store))
        for request_id, found in acting.items():
            if (earlier := known.get(request_id)) is not None:
                state: State = "decided" if earlier.decision else earlier.state
                outcomes.append(Outcome(state, request_id, earlier.hidden, earlier.asked))
                continue
            outcome = _outcome(store, embedder, places, found, waiting)
            if outcome.state in {"hidden", "ask", "unclear"}:
                if record:
                    outcome = _record(store, request_id, outcome, found)
                waiting += 1
            outcomes.append(outcome)
    return ScanReport(
        enabled=True,
        outcomes=tuple(outcomes),
        messages_unread=len(messages) - len(read),
        chars_unread=chars,
        requests_unread=dropped + len(detected) - len(acting),
    )


def _outcome(
    store: PgVectorStore,
    embedder: Embedder,
    places: _Conversation,
    found: _Found,
    waiting: int,
) -> Outcome:
    if waiting >= MAX_OPEN_REQUESTS:
        return Outcome("over_limit")
    if not found.request.clear:
        return Outcome("unclear")
    try:
        # Hidden memories count: a second request for the same thing must hold on its own.
        with including_hidden():
            matches = _matches(store, embedder, found.request.target)
    except TrustRefusal:
        # Without a cutoff nothing says which memory is meant. Not recorded, so a later scan tries.
        return Outcome("unavailable")
    return places.decide(matches, found)


def _requests(store: PgVectorStore, ids: list[str] | None = None) -> list[ForgetRequest]:
    """The recorded requests with these ids, or without ids the open ones; oldest first."""
    return [
        ForgetRequest(
            id=request_id,
            created_at=created_at,
            state=payload["state"],
            source=payload["source"],
            session=payload["session"],
            position=payload["position"],
            hidden=tuple(payload["hidden"]),
            asked=tuple(payload["asked"]),
            decision=None if closing is None else closing["decision"],
        )
        for request_id, created_at, payload, closing in store.forget_request_rows(ids)
    ]


def open_requests(store: PgVectorStore) -> list[ForgetRequest]:
    """The requests that wait for a person, oldest first."""
    _refuse_source_policy()
    return _requests(store)


def _open_request(store: PgVectorStore, request_id: str) -> ForgetRequest:
    _refuse_source_policy()
    found = _requests(store, [request_id])
    if not found:
        raise ForgetRequestError(f"no forget request {request_id!r} in this memory")
    if found[0].decision is not None:
        raise ForgetRequestError(f"forget request {request_id!r} was already decided: {found[0].decision}")
    return found[0]


def find_requested(store: PgVectorStore, embedder: Embedder, words: str) -> tuple[ReviewedMemory, ...] | None:
    """The served memories a user's own sentence asks to forget, or None when it holds no request
    that can be read with certainty. Changes nothing."""
    _refuse_source_policy()
    requests = [request for request in detect(words).requests if request.clear]
    if not requests:
        return None
    found = {
        source: _reviewed(store, source, hidden=False, matched=hit.chunk.text)
        for request in requests for source, hit in _matches(store, embedder, request.target).items()
    }
    return tuple(memory for memory in found.values() if memory is not None)


def _digest(rows: list[tuple[str, dict[str, Any]]]) -> str:
    return hashlib.sha256(json.dumps(sorted(text for text, _ in rows)).encode()).hexdigest()


def _reviewed(store: PgVectorStore, source: str, *, hidden: bool, matched: str | None = None) -> ReviewedMemory | None:
    """A memory as a person is shown it: the text that matched, else how it begins. None once it
    has no text left."""
    rows = store.texts_for_sources([source])
    if not rows:
        return None
    # Only a generation store has this read. There `rows` holds the older versions too, which an
    # erasure also takes, and nothing says which row is served.
    read_served = getattr(store, "source_chunk_texts", None)
    with including_hidden():
        served: list[str] = [] if read_served is None else read_served(source)
    begins = served[0] if served else min(rows, key=lambda row: row[1].get("ord") or 0)[0]
    excerpt = (matched or begins)[:_EXCERPT_CHARS]
    held = {(metadata.get("ord"), text) for text, metadata in rows}
    return ReviewedMemory(source, excerpt, hidden, sum(len(text) for _, text in held) - len(excerpt), _digest(rows))


def review_request(store: PgVectorStore, request_id: str, embedder: Embedder | None = None) -> Review:
    """The memories a request names, with how each begins, and with `embedder` the matches stored
    since. The text is for the person deciding: it includes what is hidden from everybody else."""
    request = _open_request(store, request_id)
    names = dict.fromkeys((*request.hidden, *request.asked))
    memories = [_reviewed(store, name, hidden=name in request.hidden) for name in names]
    message = _reviewed(store, request.source, hidden=False)
    said = [text for text, _ in store.texts_for_sources([request.source])]
    added = None if embedder is None else _added(store, embedder, request, said)
    return Review(
        request, message.excerpt if message else "", tuple(memory for memory in memories if memory is not None), added
    )


def _added(
    store: PgVectorStore, embedder: Embedder, request: ForgetRequest, said: list[str]
) -> tuple[str, ...] | None:
    # What was asked for is recorded nowhere but in the user's own message.
    asked_for = [found for text in said for found in detect(text).requests]
    if len(asked_for) <= request.position or not asked_for[request.position].clear:
        return None
    try:
        with including_hidden():
            found = _matches(store, embedder, asked_for[request.position].target)
    except TrustRefusal:
        return None
    return tuple(name for name in found if name not in {request.source, *request.hidden, *request.asked})


def _refuse_inexact(
    store: PgVectorStore, names: Sequence[str], shadow_store: PgVectorStore | None = None, erased: Sequence[str] = ()
) -> None:
    """`forget_memory` also takes a file name; here it could reach a memory the person never saw. A
    name with no memory is a typing mistake, unless it is one of `erased`, which may be gone already."""
    from recall.memory_lifecycle import resolve_erasure_sources

    resolved = resolve_erasure_sources(store, list(names), shadow_store)
    if inexact := [name for name in names if resolved.get(name, [name] if name in erased else []) != [name]]:
        raise ForgetRequestError(f"{inexact[0]!r} is not the exact name of one memory; nothing was erased")


def check_approved(store: PgVectorStore, memories: Sequence[ReviewedMemory], request_id: str | None = None) -> None:
    """Refuse an erasure a person approved from `memories` when one has changed since, or when
    somebody decided the request meanwhile. Call it right before erasing."""
    if request_id is not None:
        _open_request(store, request_id)
    _refuse_inexact(store, [memory.source for memory in memories])
    if changed := [m.source for m in memories if _digest(store.texts_for_sources([m.source])) != m.digest]:
        raise ForgetRequestError(f"{changed[0]!r} changed while the question was open; nothing was erased")


def close_erased(store: PgVectorStore, request_id: str, erased: Sequence[str], *, decided_by: str) -> None:
    """Close a request whose approved memories the caller has erased."""
    _close(store, _open_request(store, request_id), "erased", decided_by, erased)


def _close(store: PgVectorStore, request: ForgetRequest, decision: str, decided_by: str, erased: Sequence[str]) -> None:
    store.append_audit_event(
        FORGET_REQUEST_CLOSED_EVENT,
        {"scope": _scope(store), "decision": decision, "erased": list(erased)},
        actor=decided_by,
        event_id=request.id + CLOSED_SUFFIX,
    )


def confirm_request(
    store: PgVectorStore,
    request_id: str,
    *,
    sources: Sequence[str] | None = None,
    decided_by: str = "application",
    shadow_store: PgVectorStore | None = None,
    control_plane: ControlPlane | None = None,
    embedder: Embedder | None = None,
) -> ForgetResult:
    """Erase memories for good, whole memories and not sentences, and close the request.

    The default is every memory the request hides; `sources` names others instead, exactly as
    `review_request` shows them, and a hidden memory left out of it is served again. The erasure is
    `forget_memory`'s. The request stays open when it fails, or when its message warns that a
    trace is left: calling this again tries the rest.
    """
    from recall.memory_lifecycle import forget_memory

    request = _open_request(store, request_id)
    chosen = list(dict.fromkeys(request.hidden if sources is None else sources))
    if not chosen:
        raise ForgetRequestError(f"forget request {request_id!r} hides no memory; name the ones to erase, or dismiss it")
    _refuse_inexact(store, chosen, shadow_store, (*request.hidden, *request.asked))
    result = forget_memory(store, chosen, shadow_store, control_plane, embedder=embedder)
    if erasure_complete(result.message):
        _close(store, request, "erased", decided_by, chosen)
    return result


def dismiss_request(store: PgVectorStore, request_id: str, *, decided_by: str = "application") -> ForgetRequest:
    """Close a request without erasing: every memory it hid is served again, unless another open
    request hides it too."""
    request = _open_request(store, request_id)
    _close(store, request, "dismissed", decided_by, ())
    return request


def related_request_note(
    store: Any, vector: list[float] | None, cutoff: float | None, env: Mapping[str, str] | None = None
) -> str:
    """`NOTE` when a hidden memory of `store`, which hides at least one, scores above the trust
    cutoff for the question `vector` encodes, else nothing. It names no memory and quotes none."""
    if vector is None or cutoff is None or not math.isfinite(cutoff):
        return ""
    if not truthy((runtime_environment() if env is None else env).get(NOTE_VARIABLE, "1")):
        return ""
    with only_hidden():
        nearest = store.query_dense(vector, 1)
    return NOTE if nearest and nearest[0].score >= cutoff else ""
