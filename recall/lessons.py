"""Lessons for a new task: rules kept apart from the observations they were drawn from.

A memo may class itself in its `recall_graph` frontmatter under `claim`:

- an **observation** records one episode (`episode`, the `instance` it was about, its `outcome`
  and the rules it `follows`); it never claims to hold anywhere else;
- a **rule** claims to hold inside its `scope` and cites, in `evidence`, the observations it was
  drawn from.

Whether a rule is served AS a rule is not the writer's to say. `rule_statuses` decides it from the
served memos alone: a rule is `established` only when `k` distinct episodes support it,
`contested` once a later observation contradicts it, `retired` once the store no longer holds it
current, and a `candidate` otherwise. `task_lessons` then splits a trusted search into three
blocks: established rules in the task's scope, candidates only when asked for, and observations
only from episodes that have at least one instance key with the same value as the task. A memo
with no claim, or a malformed one, is in no block, so nothing reaches a task as a general rule
without being shown to be one.

The design record is private (2026-12-10); this module serves the RuleShift experiment's
harness-injected arm, which reads it in process.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from heapq import merge
from itertools import groupby, pairwise
from operator import itemgetter
from typing import Any, Literal, cast, get_args

from recall.current_state import CurrentStateProjection, StateStore, _in_snapshot, _project, _utc
from recall.errors import RecallError
from recall.frontmatter import GRAPH_KEY, reference_path_key
from recall.frontmatter_validity import _parse_bound_with_fraction
from recall.supersession import SupersessionGraph, store_supersession_graph
from recall.types import Chunk, TrustedResult

ClaimClass = Literal["observation", "rule"]
Outcome = Literal["pass", "fail"]
RuleStatus = Literal["candidate", "established", "contested", "retired"]

CLAIM_KEY = "claim"
#: The wildcard a rule's scope may give for a key: the rule holds for every value of it.
ANY = "*"
_FIELDS: dict[str, frozenset[str]] = {
    "observation": frozenset({"class", "at", "episode", "instance", "outcome", "follows", "rule_key", "value"}),
    "rule": frozenset({"class", "at", "scope", "evidence", "rule_key", "value"}),
}


class _DimensionConflictError(ValueError, RecallError):
    """Two names in a claim dimension normalize to one key with different values."""


@dataclass(frozen=True)
class Claim:
    """One memo's parsed claim."""

    claim_class: ClaimClass
    at: datetime
    episode: str | None = None
    instance: tuple[tuple[str, str], ...] = ()
    outcome: Outcome | None = None
    follows: tuple[str, ...] = ()
    scope: tuple[tuple[str, str], ...] = ()
    evidence: tuple[str, ...] = ()
    rule_key: str | None = None
    value: Any = None
    _at_fraction: tuple[datetime, str] | None = field(default=None, compare=False, repr=False, kw_only=True)
    _ambiguous_instance: bool = field(default=False, repr=False, kw_only=True)
    _null_value_declared: bool = field(default=False, repr=False, kw_only=True)


@dataclass(frozen=True)
class ClaimRecord:
    """A served memo with a readable claim, whether the store holds it current, whether a
    correction supersedes it, including where the supersession state is in conflict, and whether it
    is `replaced`: superseded, with a chain of corrections that reaches a valid one nothing
    supersedes at that time. A correction since forgotten or pruned counts; a withdrawn one does
    not."""

    source: str
    claim: Claim
    current: bool
    superseded: bool = False
    replaced: bool = False


@dataclass(frozen=True)
class Lesson:
    source: str
    chunk_id: str
    text: str
    status: RuleStatus | None
    support: int


@dataclass(frozen=True)
class Lessons:
    rules: tuple[Lesson, ...]
    candidates: tuple[Lesson, ...]
    cases: tuple[Lesson, ...]


def _text(raw: Mapping[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"claim.{key} must be a non-empty string")
    return value.strip()


def _pairs(raw: Mapping[str, Any], key: str) -> tuple[tuple[str, str], ...]:
    value = raw.get(key, {})
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip() for k, v in value.items()
    ):
        raise ValueError(f"claim.{key} must map names to non-empty strings")
    return tuple(sorted({(k.strip(), v.strip()) for k, v in value.items()}))


def _nfc(value: Any) -> Any:
    return unicodedata.normalize("NFC", value) if isinstance(value, str) else value


def _nfc_pairs(pairs: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    return {(_nfc(name), _nfc(value)) for name, value in pairs}


def _conflicting_name(pairs: Iterable[tuple[str, str]]) -> str | None:
    return next((name for (previous, _), (name, _) in pairwise(sorted(pairs)) if previous == name), None)


def _has_dimension_conflict(pairs: tuple[tuple[str, str], ...], field: str, *, indexed: bool) -> bool:
    conflict = _conflicting_name(pairs)
    refused = conflict or _conflicting_name(_nfc_pairs(pairs))
    if refused is not None and not indexed:
        raise _DimensionConflictError(f"claim.{field} has conflicting values for {refused!r}")
    return conflict is not None


def _names(raw: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"claim.{key} must be a list of non-empty strings")
    return tuple(item.strip() for item in value)


def parse_claim(raw: object) -> Claim:
    """Validate a declared claim for authoring."""
    return _parse_claim(raw)


def _parse_claim(raw: object, *, indexed: bool = False) -> Claim:
    if not isinstance(raw, Mapping):
        raise ValueError("claim must be an object")
    if raw.get("class") not in get_args(ClaimClass):
        raise ValueError("claim.class must be observation or rule")
    claim_class = cast("ClaimClass", raw["class"])
    if any(not isinstance(key, str) for key in raw):
        raise ValueError("claim keys must be strings")
    unknown = sorted(set(raw) - _FIELDS[claim_class])
    if unknown:
        raise ValueError(f"claim has keys a {claim_class} does not take: {', '.join(unknown)}")
    at, fraction = _parse_bound_with_fraction(raw.get("at"), "claim.at")
    at_fraction = (at, fraction) if fraction else None
    rule_key = _text(raw, "rule_key")
    if "value" in raw and rule_key is None:
        raise ValueError("claim.value needs claim.rule_key")
    null_declared = "value" in raw and raw["value"] is None
    if claim_class == "rule":
        evidence = _names(raw, "evidence")
        if not evidence:
            raise ValueError("a rule must cite the observations it rests on in claim.evidence")
        scope = _pairs(raw, "scope")
        # Indexed rules retain their original conjunction of scope predicates.
        _has_dimension_conflict(scope, "scope", indexed=indexed)
        return Claim("rule", at, scope=scope, evidence=evidence,
                     rule_key=rule_key, value=raw.get("value"), _at_fraction=at_fraction,
                     _null_value_declared=null_declared)
    episode = _text(raw, "episode")
    if episode is None:
        raise ValueError("an observation must name its claim.episode")
    outcome = raw.get("outcome")
    if outcome is not None and outcome not in get_args(Outcome):
        raise ValueError("claim.outcome must be pass or fail")
    instance = _pairs(raw, "instance")
    follows = _names(raw, "follows")
    ambiguous_instance = _has_dimension_conflict(instance, "instance", indexed=indexed)
    spelled = _nfc_pairs(instance)
    respelled_conflict = len(dict(spelled)) < len(spelled)
    # A conflict does not erase the observation's independent evidence against a rule.
    return Claim("observation", at, episode=episode, instance=() if ambiguous_instance else instance,
                 outcome=cast("Outcome | None", outcome), follows=follows,
                 rule_key=rule_key, value=raw.get("value"), _at_fraction=at_fraction,
                 _ambiguous_instance=ambiguous_instance or respelled_conflict, _null_value_declared=null_declared)


def _claim_declaration(chunk: Chunk) -> object:
    graph = chunk.metadata.get(GRAPH_KEY)
    return graph.get(CLAIM_KEY) if isinstance(graph, Mapping) else None


def _chunk_version(chunk: Chunk) -> tuple[str, object, object, object]:
    return chunk.text, chunk.metadata.get("file"), chunk.metadata.get("content_hash"), _claim_declaration(chunk)


def claim_of(chunk: Chunk) -> Claim | None:
    """A chunk's claim, or None if strict validation of its declaration fails."""
    return _claim_of(chunk)


def _claim_of(chunk: Chunk, *, indexed: bool = False) -> Claim | None:
    raw = _claim_declaration(chunk)
    if raw is None:
        return None
    try:
        return _parse_claim(raw, indexed=indexed)
    except ValueError:
        return None


def _stem(source: str) -> str:
    return reference_path_key(source).rsplit("/", 1)[-1]


def _is_replaced(graph: SupersessionGraph, source: str, as_of: datetime, hidden: Callable[[str], bool]) -> bool:
    """Whether some chain of corrections of `source` reaches one valid at `as_of` that is not `hidden`.

    The graph keeps the corrections of a forgotten or pruned memo, and drops a withdrawn memo's."""
    seen = {source}
    pending = [source]
    while pending:
        node = pending.pop()
        if not all(map(hidden, graph.live_claimants(node, now=as_of))):
            return True
        further = set(graph.live_claimants(node)) - seen
        seen |= further
        pending.extend(further)
    return False


def _named_claims(
    store: StateStore, as_of: datetime | None, hit_ids: frozenset[str] = frozenset(),
) -> tuple[dict[str, ClaimRecord], Callable[[Chunk], str], dict[tuple[str, str], Chunk]]:
    """Read claims, their memo naming rule, and matching indexed chunks in one snapshot."""

    def read(
        projection: CurrentStateProjection,
    ) -> tuple[dict[str, ClaimRecord], Callable[[Chunk], str], dict[tuple[str, str], Chunk]]:
        assert projection.dependency_projection is not None
        key_for = projection.dependency_projection.key_for
        states = {record.source: record for record in projection.records}
        graph = store_supersession_graph(store)

        @cache
        def hidden(source: str) -> bool:
            return bool(graph.successor_path(source, now=projection.as_of))

        records: dict[str, ClaimRecord] = {}
        chunks: dict[tuple[str, str], Chunk] = {}
        for chunk in store.iter_chunks():
            if chunk.id in hit_ids:
                chunks[chunk.source, chunk.id] = chunk
            source = key_for(chunk)
            if source in records:
                continue
            claim = _claim_of(chunk, indexed=True)
            if claim is None:
                continue
            state = states.get(source)
            superseded = state is not None and (
                bool(state.successor_chain) or "multiple_live_successors" in state.diagnostics
            )
            replaced = superseded and _is_replaced(graph, source, projection.as_of, hidden)
            records[source] = ClaimRecord(
                source, claim, state is not None and state.state == "current", superseded, replaced,
            )
        return records, key_for, chunks

    instant = _utc(as_of or datetime.now(UTC))
    return _in_snapshot(
        store, lambda generation_id: read(_project(store, instant, generation_id)),
    )


def claim_records(store: StateStore, as_of: datetime | None = None) -> dict[str, ClaimRecord]:
    """Readable indexed claims keyed by root-relative file, or by absolute source for shared paths.

    This preserves stored scope predicates and keeps observations with conflicting instance
    aliases for contradiction checks, while withholding their case matches and support. Different
    values under two Unicode spellings of one name withhold only the support.
    """
    return _named_claims(store, as_of)[0]


def _by_stem(records: Iterable[ClaimRecord]) -> dict[str, ClaimRecord]:
    """Records by memo stem; a stem two memos share resolves to nothing rather than to either."""
    found: dict[str, ClaimRecord | None] = {}
    for record in records:
        stem = _stem(record.source)
        found[stem] = None if stem in found else record
    return {stem: record for stem, record in found.items() if record is not None}


def _is_later(observation: Claim, rule: Claim) -> bool:
    rule_fraction = rule._at_fraction
    if rule_fraction is None or rule_fraction[0] != rule.at:
        return observation.at > rule.at
    if observation.at > rule.at:
        return True
    if observation.at < rule.at:
        return False

    # Both instants project to the same tick. The exact tick follows every rounded instant.
    observation_fraction = observation._at_fraction
    return (
        observation_fraction is None
        or observation_fraction[0] != observation.at
        or observation_fraction[1] > rule_fraction[1]
    )


def _declares_value(claim: Claim) -> bool:
    return claim.value is not None or claim._null_value_declared


def _outside_scope(observation: Claim, rule: Claim) -> bool:
    """Whether the observation's instance gives a name the rule's scope fixes a value the scope does not allow."""
    if observation._ambiguous_instance:
        return False
    stated = dict(_nfc_pairs(observation.instance))
    return any(value != ANY and stated.get(name, value) != value for name, value in _nfc_pairs(rule.scope))


def _same_value(left: Any, right: Any) -> bool:
    """Whether two claim values, or the values nested in them, are the same.

    A bool equals only a bool, and strings and mapping keys compare in NFC; anything else compares
    with `==`, so 1 equals 1.0. A mapping with two keys that share one NFC spelling equals only a
    mapping with the same keys as written, and its values follow the same rule. The walk keeps its
    own stack, because a stored value may nest lists and mappings deeper than Python recurses, and
    compares each pair of objects once, so a cycle of them ends.
    """
    pending = [(left, right)]
    compared: set[tuple[int, int]] = set()
    while pending:
        one, other = pending.pop()
        if (id(one), id(other)) in compared:
            continue
        compared.add((id(one), id(other)))
        if isinstance(one, list) and isinstance(other, list):
            if len(one) != len(other):
                return False
            pending.extend(zip(one, other, strict=True))
        elif isinstance(one, Mapping) and isinstance(other, Mapping):
            fields, other_fields = (
                {(isinstance(key, bool), _nfc(key)): value for key, value in mapping.items()} for mapping in (one, other)
            )
            if len(fields) < len(one) or len(other_fields) < len(other):
                fields, other_fields = (
                    {(isinstance(key, bool), key): value for key, value in mapping.items()} for mapping in (one, other)
                )
            if fields.keys() != other_fields.keys():
                return False
            pending.extend((value, other_fields[key]) for key, value in fields.items())
        elif isinstance(one, bool) is not isinstance(other, bool) or _nfc(one) != _nfc(other):
            return False
    return True


def _contradicts(observation: Claim, rule: Claim, failed_follower: bool) -> bool:
    if not _is_later(observation, rule):
        return False
    if not failed_follower and not (_declares_value(observation) and _declares_value(rule)):
        return False
    if _outside_scope(observation, rule):
        return False
    return failed_follower or not _same_value(observation.value, rule.value)


def _supports(observation: Claim, rule: Claim) -> bool:
    if observation.outcome == "fail" or observation._ambiguous_instance:
        return False
    if _outside_scope(observation, rule):
        return False
    return (
        rule.rule_key is None
        or _nfc(observation.rule_key) != _nfc(rule.rule_key)
        or _same_value(observation.value, rule.value)
    )


def _validate_support_threshold(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive int")


def rule_statuses(records: Mapping[str, ClaimRecord], k: int) -> dict[str, tuple[RuleStatus, int]]:
    """Each rule's status and the count of distinct episodes that support it.

    Support counts EPISODES, so one episode cited five times, or written up in five memos, counts
    once. A cited name that resolves to no observation, or to a failed or disagreeing one, adds
    nothing. A later contradiction outranks any amount of support: the rule is `contested`.
    A superseded observation does not support a rule. It still contradicts one unless it is
    `replaced` (`ClaimRecord`), so failures that only supersede each other keep the rule contested.
    An observation that is only expired or not yet valid still counts.
    An observation outside the rule's `scope` neither supports nor contradicts it: its `instance`
    gives, for a name the scope fixes, a value the scope does not allow. `ANY` allows every value.
    An instance that does not state a name the scope fixes is not outside, so it still counts. One
    with conflicting values for a name is not outside either: it still contradicts, and never supports.
    A `rule_key`, and the names and values of a `scope` and an `instance`, match here in any Unicode
    spelling, and `_same_value` says when two values agree.
    """
    _validate_support_threshold(k)
    stems = _by_stem(records.values())
    observations = [
        record.claim for record in records.values()
        if record.claim.claim_class == "observation" and not record.replaced
    ]
    followed: dict[str, list[tuple[int, bool]]] = {}
    keyed: dict[str, list[tuple[int, bool]]] = {}
    for index, observation in enumerate(observations):
        if observation.outcome == "fail":
            for followed_stem in dict.fromkeys(map(_stem, observation.follows)):
                followed.setdefault(followed_stem, []).append((index, True))
        if observation.rule_key is not None:
            keyed.setdefault(_nfc(observation.rule_key), []).append((index, False))

    statuses: dict[str, tuple[RuleStatus, int]] = {}
    for source, record in records.items():
        rule = record.claim
        if rule.claim_class != "rule":
            continue
        episodes = {
            cited.claim.episode for name in rule.evidence
            if (cited := stems.get(_stem(name))) is not None and not cited.superseded
            and cited.claim.claim_class == "observation" and _supports(cited.claim, rule)
        }
        support = len(episodes)
        if not record.current:
            statuses[source] = ("retired", support)
            continue
        failures = followed.get(_stem(source), ())
        same_key = keyed.get(_nfc(rule.rule_key), ()) if rule.rule_key is not None else ()
        # Merge in observation order. On overlap the failed-follower entry comes first.
        candidates = merge(failures, same_key, key=itemgetter(0))
        if any(
            _contradicts(observations[index], rule, next(group)[1])
            for index, group in groupby(candidates, key=itemgetter(0))
        ):
            statuses[source] = ("contested", support)
        else:
            statuses[source] = ("established" if support >= k else "candidate", support)
    return statuses


def _in_scope(rule_scope: tuple[tuple[str, str], ...], scope: Mapping[str, str]) -> bool:
    task = _nfc_pairs(scope.items())
    names = {name for name, _ in task}
    return all(name in names if value == ANY else (name, value) in task for name, value in _nfc_pairs(rule_scope))


def _shares_instance(instance: tuple[tuple[str, str], ...], task_instance: Mapping[str, str]) -> bool:
    return not _nfc_pairs(instance).isdisjoint(_nfc_pairs(task_instance.items()))


def task_lessons(
    store: StateStore,
    result: TrustedResult,
    *,
    scope: Mapping[str, str],
    instance: Mapping[str, str],
    k: int = 2,
    include_candidates: bool = False,
    max_rules: int = 5,
    max_cases: int = 3,
    as_of: datetime | None = None,
) -> Lessons:
    """The rules, candidates and cases a new task may be shown, in `result`'s ranked order.

    A hit is eligible if its verdict is `ok` and it still matches the indexed chunk. Each memo
    appears at most once, by its best ranked eligible chunk. An observation is a case only if it
    has at least one `instance` key with the same value as the task's `instance`. `max_rules` limits
    the rules and the candidates, each on its own, and `max_cases` the cases; 0 gives an empty block.
    """
    for name, limit in (("max_rules", max_rules), ("max_cases", max_cases)):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"{name} must be a non-negative int")
    hits = tuple(hit for hit in result.hits if hit.verdict == "ok")
    if not hits:
        _validate_support_threshold(k)
        return Lessons((), (), ())
    hit_ids = frozenset(hit.chunk.id for hit in hits)
    records, key_for, chunks = _named_claims(store, as_of, hit_ids)
    statuses = rule_statuses(records, k)
    blocks: dict[str, list[Lesson]] = {"rules": [], "candidates": [], "cases": []}
    seen: set[str] = set()
    for hit in hits:
        source = key_for(hit.chunk)
        record = records.get(source)
        if record is None or source in seen:
            continue
        indexed = chunks.get((hit.chunk.source, hit.chunk.id))
        if indexed is None or _chunk_version(indexed) != _chunk_version(hit.chunk):
            continue
        seen.add(source)
        claim = record.claim
        if claim.claim_class == "observation":
            block = "cases" if _shares_instance(claim.instance, instance) else None
            status, support = None, 0
        else:
            status, support = statuses[source]
            in_scope = _in_scope(claim.scope, scope)
            block = ("rules" if status == "established" and in_scope
                     else "candidates" if status == "candidate" and in_scope and include_candidates
                     else None)
        if block is not None:
            blocks[block].append(Lesson(source, hit.chunk.id, hit.chunk.text, status, support))
    return Lessons(tuple(blocks["rules"][:max_rules]), tuple(blocks["candidates"][:max_rules]),
                   tuple(blocks["cases"][:max_cases]))
