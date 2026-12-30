"""The supersession resolution rule: pure, DB-free, and shared by every reader of the graph.

Moved out of `recall.store` so the graph, state and evidence readers can use it without
loading the storage layer. `recall.store` re-exports every name.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import cast

from recall.frontmatter import (
    NoRepresentableValidityInstant,
    SUPERSEDES_HELD_KEY,
    supersedes_targets,
    validity_bounds,
)
from recall.source_identity import nfc as _nfc
from recall.source_identity import source_identity
from recall.supersession_model import (
    ReferenceIndex,
    reference_path_key as reference_path_key,
    reference_stem_key as reference_stem_key,
    FORGOTTEN_RECORD as FORGOTTEN_RECORD,
    SUPERSESSION_RECORD_TYPES as SUPERSESSION_RECORD_TYPES,
    SUPERSEDES_APPROVED_AT_KEY,
    WITHDRAWN_RECORD as WITHDRAWN_RECORD,
    RecordClaim as RecordClaim,
    SupersessionRecord as SupersessionRecord,
    SupersessionRow as SupersessionRow,
    _aware as _aware,
    _row_parts as _row_parts,
    latest_records as latest_records,
    records_from_rows as records_from_rows,
)
from recall.uploads import in_upload_staging


def chunk_supersedes_targets(metadata: Mapping[str, object]) -> tuple[str, ...]:
    """The references a chunk's metadata declares, read as `SUPERSEDES_TARGET_ROWS_SQL` reads them.

    Every Python reader of chunk metadata goes through this, so a fallback path cannot see an
    edge the store's scan does not, or the reverse. Compiled AML records declare RECORD ids, not
    file references, and are read as declaring none, here and in the SQL; see there for why.
    """
    if metadata.get("record_type") == "compiled":
        return ()
    return supersedes_targets(metadata.get("supersedes"))


#: One row per declared `supersedes` reference, for a chunk row aliased ``c``. Used with
#: ``CROSS JOIN LATERAL (...) AS t`` and selected as ``t.supersedes``.
#:
#: A markdown memo declaring several references stores them as a JSON ARRAY (one reference is
#: still a plain string, see `recall.frontmatter._supersedes_value`), and ``->>`` on an array
#: returns its JSON text, which resolved as ONE dangling target named ``["a.md", "b.md"]``.
#: Arrays are therefore expanded to one row each, and a row with no reference, or an empty
#: array, still yields one row with NULL, because every file must reach the resolver.
#:
#: Compiled AML records (``record_type = 'compiled'``) declare NOTHING here: each yields one
#: NULL row, exactly as `chunk_supersedes_targets` reads them. They store an array under this
#: key too, of RECORD ids rather than file references, and the AML service resolved those itself
#: (`PgVectorStore.explicit_superseded_chunk_ids`). Two other readings were rejected:
#:
#: - ``->>`` text, which they had until this was written, made every compiled row a dangling
#:   claim on a target named ``[]`` or ``["mem_…"]``. `supersedes_key` keeps the quotes, so
#:   these never matched a file, but they filled `supersession_all`'s edges and candidates, and
#:   the store-backed reasoning graph reported edges its own fallback did not see.
#: - Expanding the array would make those references LIVE, because a compiled record's file is
#:   ``{chunk_id}.md`` and the ids name chunks. That changes the trust layer's verdicts for an
#:   AML table, which is a measured decision about the AML service's semantics, not a parser fix.
SUPERSEDES_TARGET_ROWS_SQL = """
    SELECT jsonb_array_elements_text(c.metadata->'supersedes') AS supersedes
    WHERE COALESCE(jsonb_typeof(c.metadata->'supersedes'), '') = 'array'
      AND COALESCE(c.metadata->>'record_type', '') <> 'compiled'
    UNION ALL
    SELECT CASE
             WHEN COALESCE(c.metadata->>'record_type', '') = 'compiled' THEN NULL
             WHEN COALESCE(jsonb_typeof(c.metadata->'supersedes'), '') = 'array' THEN NULL
             ELSE c.metadata->>'supersedes'
           END
    WHERE CASE
            WHEN COALESCE(c.metadata->>'record_type', '') = 'compiled' THEN true
            WHEN COALESCE(jsonb_typeof(c.metadata->'supersedes'), '') = 'array'
            THEN jsonb_array_length(c.metadata->'supersedes') = 0
            ELSE true
          END
"""


def supersession_rows_sql(
    table: str, *, source_column: str, scope: str, include_held: bool = False, include_approval: bool = False,
) -> str:
    """The supersession scan, one row per distinct (file, claim, source, raw window).

    `scope` is the WHERE condition on the chunk alias ``c`` (tenant, and generation where the
    table has them). Rows are ``(file, supersedes, first_indexed, source, valid_from,
    valid_until)``, the shape `resolve_supersession_graph` reads: the source, because files are
    told apart by ROOT as well as path, and the validity bounds as written, because a successor
    hides its predecessor only inside its own window. Distinct raw bounds must reach the
    resolver: reducing them with `min`/`max` can hide an unreadable or disagreeing chunk. The
    resolver compares parsed windows, so equivalent date spellings still agree. `ORDER BY` is
    load-bearing (`PgVectorStore.supersession_all`).

    The date is when an approved claim took effect, or the chunk's first write otherwise.
    `include_approval` retains whether the date came from approval for removal records.
    `include_held` appends the distinct held metadata values in each group from the same snapshot.

    Every interpolated part is an identifier or a condition fixed by the calling store, never a
    request value; the tenant and generation stay bound parameters.
    """
    held = (
        f", jsonb_agg(DISTINCT c.metadata->'{SUPERSEDES_HELD_KEY}') "
        f"FILTER (WHERE c.metadata ? '{SUPERSEDES_HELD_KEY}') AS held"
        if include_held else ""
    )
    approval = (
        ", CASE WHEN count(a.approved_at) = count(*) THEN min(a.approved_at) END AS approved_at"
        if include_approval else ""
    )
    stamp = f"c.metadata->'{SUPERSEDES_APPROVED_AT_KEY}'->>t.supersedes"
    return f"""
        SELECT c.metadata->>'file' AS file,
               t.supersedes AS supersedes,
               min(COALESCE(a.approved_at, c.first_indexed_at, c.indexed_at)) AS first_indexed,
               c.{source_column} AS source,
               c.metadata->>'valid_from' AS valid_from,
               c.metadata->>'valid_until' AS valid_until{approval}{held}
        FROM {table} AS c
        CROSS JOIN LATERAL ({SUPERSEDES_TARGET_ROWS_SQL}) AS t
        CROSS JOIN LATERAL (
            SELECT CASE WHEN length({stamp}) = 32 AND right({stamp}, 6) = '+00:00'
                        AND pg_input_is_valid({stamp}, 'timestamp with time zone')
                        THEN ({stamp})::timestamptz END AS approved_at
        ) AS a
        WHERE {scope} AND c.metadata ? 'file'
        GROUP BY 1, 2, 4, 5, 6
        ORDER BY 1, 2, 4, 5, 6
    """  # noqa: S608


#: A superseded file -> every document claiming to supersede it, in scan order, each with when
#: that claim was first written (``None`` when unknown). A LIST rather than one winner, because
#: choosing a single superseder discards the information a point-in-time replay needs: where two
#: documents supersede the same target, the one live at a past instant is often not the one live
#: today, and picking by any time-independent rule answers a different question.
EdgeCandidates = dict[str, list[tuple[str, "datetime | None"]]]

#: A document's validity window as `validity_bounds` reads it: tz-aware UTC, `valid_until`
#: inclusive to the end of its day, either bound None when open.
Window = tuple["datetime | None", "datetime | None"]


def parse_window(valid_from: object, valid_until: object) -> Window | None:
    """`(start, end)` for a document's declared bounds, or None when they cannot be read.

    None is UNKNOWN, and an unknown window keeps the edge applying at every instant, which is the
    behaviour before windows were read: fail closed, because a successor whose window cannot be
    parsed is still a document that says the predecessor is stale. An authored end before its
    start is malformed. A well-ordered window between clock ticks is known to never hold.
    """
    try:
        return validity_bounds({"valid_from": valid_from, "valid_until": valid_until})
    except NoRepresentableValidityInstant as exc:
        return exc.bounds
    except (TypeError, ValueError):
        return None


def window_contains(window: Window | None, instant: datetime) -> bool:
    """Whether `instant` lies in `window`; an unknown window (None) holds at every instant."""
    if window is None:
        return True
    start, end = window
    moment = instant if instant.tzinfo is not None else instant.replace(tzinfo=UTC)
    return (start is None or start <= moment) and (end is None or moment <= end)


def windows_overlap(window: Window | None, other: Window) -> bool:
    """Whether the windows share some time; an unknown window (None) overlaps every one.

    One window ending at the instant the other starts is a handover, not an overlap. A window that
    is itself a single instant overlaps every window that contains that instant, bounds included.
    """
    if window is None:
        return True
    starts = [start for start in (window[0], other[0]) if start is not None]
    ends = [end for end in (window[1], other[1]) if end is not None]
    if not starts or not ends:
        return True
    latest_start, earliest_end = max(starts), min(ends)
    if latest_start == earliest_end:
        return (latest_start, earliest_end) in (window, other)
    return latest_start < earliest_end


def _dangling_key(reference: str) -> str:
    """The key a claim that matches no file is filed under: its raw last segment, a backslash
    read as a slash. One rule, so a withdrawn memo's dangling target is spliced under the key
    its live claimants' winner uses."""
    return reference.replace("\\", "/").rsplit("/", 1)[-1]


def place_graph_key(key: str, file_of_source: Mapping[str, str], collided: Collection[str]) -> str | None:
    """The root-relative file a graph `key` names, for a source policy to decide on, or None.

    A file two roots hold is keyed by its absolute source (`SupersessionGraph.key`), which no
    policy rule is written against: such a key is mapped back through `file_of_source` (the
    caller's chunks, source to file). None when it cannot be placed: the source of a collided
    file the caller holds no chunk of, or a file nested under a collided name. Shared by the
    records lookup and the trust gate's withholding, so the two withhold the same names.
    """
    mapped = file_of_source.get(key)
    if mapped is not None and mapped in collided:
        return mapped
    posix = key.replace("\\", "/")
    if any(posix.endswith("/" + name.replace("\\", "/")) for name in collided):
        return None
    return key


@dataclass(frozen=True)
class SupersessionGraph:
    """One resolution of a corpus's ``supersedes:`` claims, read the same way by every reader.

    `edges`, `unresolved` and `candidates` are what `supersession_all()` has always returned.
    `windows` holds each CLAIMANT's validity window, keyed like the edges, for the window rule: a
    successor hides its predecessor only while the successor itself is valid. A claimant missing
    from `windows` has an unknown window and its edges apply at every instant.

    Files are keyed by their root-relative path. A path that more than one ROOT holds (two
    projects' `README.md` in one tenant) is in `collided`, and each of those files is keyed by its
    absolute source instead, so the two stay two documents; `key` computes a hit's key either way.
    """

    edges: dict[str, str] = field(default_factory=dict)
    unresolved: frozenset[str] = frozenset()
    candidates: EdgeCandidates = field(default_factory=dict)
    windows: Mapping[str, Window] = field(default_factory=dict)
    collided: frozenset[str] = frozenset()
    #: claimant -> the references it declares that name several files (so resolve to none).
    ambiguous_claims: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: The index every reference of this resolution was matched with, for a reader that resolves
    #: one more reference the same way (`recall_resolve_reference`). Read-only; None for a graph
    #: built from parts.
    references: ReferenceIndex | None = field(default=None, compare=False, repr=False)
    #: older file -> the files whose claim to supersede it waits for a person's approval
    #: (`recall.supersession_hold`). They retire nothing; a reader shows them beside the hit.
    held: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_parts(
        cls,
        edges: Mapping[str, str],
        unresolved: frozenset[str] = frozenset(),
        candidates: EdgeCandidates | None = None,
        windows: Mapping[str, Window] | None = None,
    ) -> SupersessionGraph:
        """A graph from the three-part shape a store or a hand-built caller already has."""
        return cls(
            edges=dict(edges),
            unresolved=frozenset(unresolved),
            candidates=dict(candidates or {}),
            windows=dict(windows or {}),
        )

    def key(self, file: str, source: str | None = None) -> str:
        """The key a chunk with this root-relative `file` and absolute `source` is known by."""
        if file in self.collided and source:
            return source
        return file

    def parts(self) -> tuple[dict[str, str], frozenset[str], EdgeCandidates]:
        """``(edges, unresolved, candidates)``, copied, as `supersession_all()` returns them."""
        return (
            dict(self.edges),
            self.unresolved,
            {target: list(claims) for target, claims in self.candidates.items()},
        )

    def copy(self) -> SupersessionGraph:
        """A copy whose maps a caller may change without reaching a store's cache."""
        edges, unresolved, candidates = self.parts()
        return SupersessionGraph(
            edges,
            unresolved,
            candidates,
            dict(self.windows),
            self.collided,
            dict(self.ambiguous_claims),
            self.references,
            dict(self.held),
        )

    def successor(
        self, key: str, now: datetime | None = None, known_as_of: datetime | None = None
    ) -> str | None:
        """What hides `key` at valid time `now` and transaction time `known_as_of`, or None."""
        return resolve_successor(
            key, self.edges, self.candidates, known_as_of, now=now, windows=self.windows
        )

    def successor_path(
        self, key: str, now: datetime | None = None, known_as_of: datetime | None = None
    ) -> tuple[str, ...]:
        """The chain from `key`'s first successor to the one `successor` names."""
        return successor_path(
            key, self.edges, self.candidates, known_as_of, now=now, windows=self.windows
        )

    def live_claimants(
        self, key: str, now: datetime | None = None, known_as_of: datetime | None = None
    ) -> tuple[str, ...]:
        """Every document claiming `key`, asserted by `known_as_of` and valid at `now`."""
        _primary, every = _live_claims(key, self.edges, self.candidates, known_as_of)
        if now is None:
            return tuple(every)
        return tuple(f for f in every if window_contains(self.windows.get(f), now))

    def on_cycle(self, key: str, known_as_of: datetime | None = None) -> bool:
        """Whether following `key`'s claims, the primary one at each step, comes back round."""
        seen = {key}
        cur = key
        while True:
            _primary, every = _live_claims(cur, self.edges, self.candidates, known_as_of)
            if not every:
                return False
            if every[0] in seen:
                return True
            seen.add(every[0])
            cur = every[0]


def as_supersession_graph(
    value: SupersessionGraph | Mapping[str, str],
    unresolved: frozenset[str] = frozenset(),
    candidates: EdgeCandidates | None = None,
) -> SupersessionGraph:
    """`value` itself when it is a graph (with `unresolved` added), else a graph of the parts."""
    if isinstance(value, SupersessionGraph):
        if not unresolved and candidates is None:
            return value
        return SupersessionGraph(
            value.edges,
            value.unresolved | frozenset(unresolved),
            value.candidates if candidates is None else candidates,
            value.windows,
            value.collided,
            value.ambiguous_claims,
            value.references,
            value.held,
        )
    return SupersessionGraph.from_parts(value, unresolved, candidates)


def stored_supersession_graph(store: object) -> SupersessionGraph | None:
    """`store.supersession_graph()` when the store has it and it answers a graph, else None."""
    reader = getattr(store, "supersession_graph", None)
    if callable(reader):
        graph = reader()
        if isinstance(graph, SupersessionGraph):
            return graph
    return None


def store_supersession_graph(store: object) -> SupersessionGraph:
    """`store`'s resolved graph, windows included, by the one fallback every reader shares.

    The store's own graph (`stored_supersession_graph`), else one from the three-part
    `supersession_all()`, else from the two-part `supersession()`, else an empty graph. Written
    once: five readers carried their own copy and fell back differently, and the trust path took
    whatever `supersession_graph()` returned as a graph (2026-10-21 audit, CODE-001).
    """
    graph = stored_supersession_graph(store)
    if graph is not None:
        return graph
    reader_all = getattr(store, "supersession_all", None)
    if callable(reader_all):
        result = reader_all()
        if isinstance(result, Sequence) and not isinstance(result, str) and len(result) >= 2:
            candidates = (
                cast(EdgeCandidates, result[2]) if len(result) >= 3 and isinstance(result[2], Mapping) else None
            )
            return SupersessionGraph.from_parts(dict(result[0]), frozenset(result[1]), candidates)
        # Loud, not an empty graph: an empty one serves every superseded document as current,
        # where a raised error is recorded as a failed lookup by the readers that catch it.
        raise TypeError("supersession_all() must return (edges, unresolved[, candidates])")
    reader = getattr(store, "supersession", None)
    if callable(reader):
        edges, unresolved = reader()
        return SupersessionGraph.from_parts(edges, unresolved)
    return SupersessionGraph()


def _live_claims(
    cur: str,
    supersession: Mapping[str, str],
    edge_candidates: EdgeCandidates | None,
    known_as_of: datetime | None,
) -> tuple[str | None, list[str]]:
    """``(primary, every)``: the claim a chain follows from `cur`, and every live claimant.

    `primary` is `supersession[cur]` with no instant to replay, and with one the claim asserted
    LAST among those asserted by then (`resolve_successor` explains why). `every` is the primary
    first, then the other claimants in scan order, those asserted after `known_as_of` left out.
    A self-claim is no claim at any step: a document cannot supersede itself. A naive
    `known_as_of`, and a naive candidate date, are read as UTC, as the trust gate reads both
    sides: compared raw with the stores' aware dates a naive instant raised TypeError in graph
    expansion and the planner (2026-10-21 audit, NUM-002).
    """
    if known_as_of is not None:
        known_as_of = _aware(known_as_of)
    primary: str | None
    if known_as_of is None or edge_candidates is None:
        primary = supersession.get(cur)
    else:
        claims = edge_candidates.get(cur)
        if claims is None:
            # ABSENT from the map. Candidates and `supersession` come from one pass, so this means
            # hand-built, inconsistent input. Fail closed: keep demoting.
            primary = supersession.get(cur)
        else:
            live = [
                (f, None if when is None else _aware(when))
                for f, when in claims
                if f != cur and (when is None or _aware(when) <= known_as_of)
            ]
            primary = None
            best_when: datetime | None = None
            for f, when in live:
                # An undated claim is of unknown age and loses to any dated one, so a known
                # assertion decides the answer where one exists. Ties go to the later scan
                # position, which is the same rule `supersession`'s single winner uses.
                if primary is None or best_when is None or (when is not None and when >= best_when):
                    primary, best_when = f, when
    if primary == cur:
        primary = None
    every: list[str] = [primary] if primary is not None else []
    if edge_candidates is not None:
        # Membership in a set: a list made fan-in quadratic, 617 ms a hit at 8,000 claimants
        # (2026-10-21 audit, SEC-006).
        listed = set(every)
        for f, when in edge_candidates.get(cur, ()):
            if f == cur or f in listed:
                continue
            if known_as_of is not None and when is not None and _aware(when) > known_as_of:
                continue
            every.append(f)
            listed.add(f)
    return primary, every


def successor_path(
    file: str,
    supersession: Mapping[str, str],
    edge_candidates: EdgeCandidates | None = None,
    known_as_of: datetime | None = None,
    *,
    now: datetime | None = None,
    windows: Mapping[str, Window] | None = None,
) -> tuple[str, ...]:
    """The successors from `file` to the one that hides it, or ``()`` when nothing does.

    **The window rule.** A successor hides its predecessor only while the successor is itself
    valid, at valid time `now`, by its own `valid_from` and `valid_until` in `windows`. So a
    successor dated from November leaves its predecessor current until then, a bounded successor
    that has expired gives the predecessor back, and a 2020 to 2022 correction leaves today
    alone. A claimant whose window is unknown (absent from `windows`) applies at every instant,
    which is the rule before windows were read, and so does every edge when `now` or `windows` is
    None.

    **Chains.** `file` is hidden at `now` when ANY document of its chain is valid then, and the
    one named is the DEEPEST valid member: in a -> b -> c with b temporary, `a` is hidden by `b`
    inside b's window, by `c` inside c's, and current in a gap between them. The chain followed is
    the primary claim at each step; only when no member of it is valid are the other claimants
    (fan-in) searched, breadth first, so the answer with every window unknown is exactly the one
    before windows: the chain's terminal successor, or its first member for a cycle.

    With `known_as_of`, only the claims asserted by then are followed, per step.
    """

    def valid(member: str) -> bool:
        if now is None or windows is None:
            return True
        return window_contains(windows.get(member), now)

    chain: list[str] = []
    seen = {file}
    cycle = False
    cur = file
    while True:
        nxt, _every = _live_claims(cur, supersession, edge_candidates, known_as_of)
        if nxt is None:
            break
        if nxt in seen:
            cycle = True
            break
        chain.append(nxt)
        seen.add(nxt)
        cur = nxt
    # A cycle answers its first member (the walk cannot pick a deepest), anything else its
    # deepest; each falls back to the next valid member in the same order.
    order = range(len(chain)) if cycle else range(len(chain) - 1, -1, -1)
    for index in order:
        if valid(chain[index]):
            return tuple(chain[: index + 1])
    # No member of the primary chain holds at `now`. Another claimant can (fan-in): search them
    # all, breadth first, and name the deepest valid one, the first found among equals.
    parents: dict[str, str] = {}
    visited = {file}
    frontier = [file]
    best: str | None = None
    best_depth = -1
    depth = 0
    while frontier:
        depth += 1
        following: list[str] = []
        for node in frontier:
            _primary, every = _live_claims(node, supersession, edge_candidates, known_as_of)
            for claimant in every:
                if claimant in visited:
                    continue
                visited.add(claimant)
                parents[claimant] = node
                following.append(claimant)
                if depth > best_depth and valid(claimant):
                    best, best_depth = claimant, depth
        frontier = following
    if best is None:
        return ()
    path = [best]
    while parents.get(path[-1], file) != file:
        path.append(parents[path[-1]])
    return tuple(reversed(path))


def superseded_during(
    file: str,
    period: Window,
    supersession: Mapping[str, str],
    edge_candidates: EdgeCandidates | None = None,
    known_as_of: datetime | None = None,
    *,
    windows: Mapping[str, Window] | None = None,
) -> bool:
    """Whether any successor of `file`, direct or through a chain, is valid in part of `period`.

    `successor_path` answers for one instant; this answers for a whole period, for a memo whose
    own period has not started. Every claimant is followed, not only the primary one, and an
    unknown window counts as overlapping, as it does there. With `known_as_of`, only the claims
    asserted by then are followed, per step.
    """
    visited = {file}
    pending = [file]
    while pending:
        _primary, every = _live_claims(pending.pop(), supersession, edge_candidates, known_as_of)
        for claimant in every:
            if claimant in visited:
                continue
            if windows is None or windows_overlap(windows.get(claimant), period):
                return True
            visited.add(claimant)
            pending.append(claimant)
    return False


def resolve_successor(
    file: str,
    supersession: Mapping[str, str],
    edge_candidates: EdgeCandidates | None = None,
    known_as_of: datetime | None = None,
    *,
    now: datetime | None = None,
    windows: Mapping[str, Window] | None = None,
) -> str | None:
    """The successor that hides `file` at `now`, or None if none does; see `successor_path`.

    A cycle (a.md -> b.md -> a.md) cannot loop: the walk stops on the first revisit and the
    cycle member resolves to its direct successor. A self-claim (`supersedes:` the file's own
    name, an authoring mistake) is ignored at every step, not only the first: in a -> b -> c with
    c claiming itself, `a` resolves to `c`.

    With `known_as_of`, the walk sees only the edges asserted by that instant, so a point-in-time
    replay resolves to the successor that was current *then*. The filter is applied per STEP
    rather than to the final answer: in a chain a -> b -> c where only the first edge predates the
    instant, the answer is `b`. Gating the terminal successor instead would answer `c`, a document
    that had not yet superseded anything. Of several claims live at the instant, the step follows
    the one asserted LAST.

    ⚠️ **So asking about NOW two ways can give two answers, deliberately.** With fan-in where the
    later-asserted claim is not the last scan row, a plain search follows `supersession` and
    answers the scan-order winner, while `known_as_of=<any instant after both>` answers the
    latest-ASSERTED one. Pinned by `test_replay_at_now_may_differ_from_a_plain_search`.

    An edge with no recorded date applies, which is the inverse of the rule for hits with no
    recorded write time at all and deliberately so. Both are fail-closed: hiding a hit of unknown
    age would silently empty result sets for stores predating the column, while ignoring an edge
    of unknown age would serve a memory the corpus explicitly marks as stale.
    """
    path = successor_path(
        file, supersession, edge_candidates, known_as_of, now=now, windows=windows
    )
    return path[-1] if path else None


def _claim_rows(
    rows: Sequence[SupersessionRow],
) -> list[tuple[str | None, str | None, datetime | None, str | None, object, object, bool]]:
    """Each row's parts (`_row_parts`), once per reference its claim declares.

    A chunk indexed before `supersedes` could hold a list stores a flow sequence as one string,
    which the PostgreSQL scan returns as one row (`SUPERSEDES_TARGET_ROWS_SQL`); read through
    `supersedes_targets`, as `chunk_supersedes_targets` reads it, it claims each target on
    every store alike. A claim of one reference is kept exactly as stored.
    """
    out: list[tuple[str | None, str | None, datetime | None, str | None, object, object, bool]] = []
    for parts in map(_row_parts, rows):
        targets = supersedes_targets(parts[1]) if parts[1] else ()
        if len(targets) > 1:
            out.extend((parts[0], target, *parts[2:]) for target in targets)
        else:
            out.append(parts)
    return out


def resolve_supersession_graph(
    rows: Sequence[SupersessionRow],
    records: Iterable[SupersessionRecord] = (),
    tenant: str | None = None,
) -> SupersessionGraph:
    """The one resolution pass every store and reader goes through; see `_resolve_rows`.

    `records` are the store's latest `SupersessionRecord` per removed memo; each one stands in
    while its memo is not indexed, by the per-root rule `SupersessionRecord` states: its source
    has no rows, nor its file under the record's own root, and under another root the file counts
    only once the record's own root holds no rows, and never under an upload staging root. A
    store passes its `tenant`, so an upload staged for it cannot stand for a forgotten memo.
    """
    return _resolve_rows(rows, records, tenant)


def resolve_supersession_candidates(
    rows: Sequence[SupersessionRow],
) -> tuple[dict[str, str], frozenset[str], EdgeCandidates]:
    """``(winner, unresolved, candidates)`` from ``(file, supersedes, first_indexed)`` rows.

    A held edge becomes assertable when a person approves it. Other edges use B's first write,
    because the claim lives in B's
    `supersedes:` frontmatter. So it is dated by the EARLIEST `indexed_at` among the chunks of B
    that CARRY that claim: a chunk existing implies the frontmatter existed, and the earliest is
    the conservative reading. Per claim, not per file, because one file can carry several
    different `supersedes` values without any authoring mistake (`Indexer._prune_vanished` notes a
    corpus may be indexed under several roots, and `metadata['file']` is root-relative while
    `replace_sources` deletes by absolute `source`).

    ⚠️ **Known limit: this dates the CHUNK's first write, not the CLAIM's.** Chunk ids are derived
    from the file path, so editing a memo preserves them and `replace_sources` restores the
    original `first_indexed_at`. Adding a `supersedes:` line to a memo that already existed
    therefore back-dates the new edge to that memo's CREATION, and a replay between the two
    reports `superseded` at a moment the claim had not been made. Dating the claim rather than the
    row needs a per-(file, supersedes) first-seen, which this column is the wrong shape to carry:
    `first_indexed_at` answers "when did this row appear", which is the right input for the hit
    path and an approximation for the edge path. Stated rather than left to be discovered.

    `winner` is what `supersession()` has always returned and is unchanged. `candidates` is the
    superset a replay needs; see `recall.trust.resolve_successor` for how it is consumed.

    Absent approval, dates come from `first_indexed_at`, the FIRST write, preserved across re-indexing. Using
    `indexed_at` (the last write) meant editing a superseding memo re-dated its edge, so a past
    replay dropped a long-standing claim and served the stale memory as current.

    Pure and DB-free, so the rule is unit-testable without a database.
    """
    return _resolve_rows(rows).parts()


def resolve_reference(reference: str, files: Iterable[str], claimant: str = "") -> tuple[str, list[str]]:
    """What a `supersedes:` reference, written in `claimant`, names among root-relative `files`.

    Search's own rule (`ReferenceIndex.match`), for the layers that read a folder of memo files
    rather than an index (rewrite, lint, the dashboard): a reference that names a folder is matched
    by path, a bare name by its stem, and a match that is not unique is ``ambiguous``, never
    guessed. Returns ``("resolved" | "ambiguous" | "dangling" | "self", the files it could name)``.
    """
    return ReferenceIndex((file, None) for file in files).match(reference, claimant)


def _standing_records(
    records: Sequence[SupersessionRecord],
    sources: set[str],
    pairs: set[tuple[str, str | None]],
    staged: set[tuple[str, str | None]],
) -> list[SupersessionRecord]:
    """The `records` whose memo is not indexed: its source is not in `sources`, nor its file in
    `pairs` under the record's own root, as `SupersessionRecord` reads them. Under another root
    the `staged` (upload) pairs never count; at the record's own source or root every pair
    counts, an upload included (the memo itself back).

    Roots are read on the decoded location (`recall.uploads.source_location`), so an escaped
    `file://` source ends in the file it records, as `recall.dependency_invalidation` reads them.
    """
    if not records:
        return []
    # NFC-normalised, so the memo re-indexed under another Unicode form of its name (a macOS
    # checkout writes NFD) is the memo, and its live claims decide again. Not case-folded: on a
    # case-sensitive file system `Notes.md` beside `notes.md` is another memo, and must not void
    # a forget.
    def root_key(source: str, file: str) -> str | None:
        return source_identity(source, file).root

    by_root: dict[str | None, set[str]] = {}
    for file, source in pairs:
        by_root.setdefault(root_key(source, file) if source else None, set()).add(_nfc(file))
    elsewhere = {_nfc(file) for file, source in pairs - staged}
    live = {_nfc(source) for source in sources}
    standing = []
    for record in records:
        if _nfc(record.source) in live:
            continue
        name = _nfc(record.file)
        held = by_root.get(root_key(record.source, record.file))
        if held is not None:
            # Its own root is still indexed: only the memo itself, back under that root, decides.
            if name in held:
                continue
        elif name in elsewhere:
            # Its own root is gone: the corpus was re-indexed under another root.
            continue
        standing.append(record)
    return standing


def _resolve_rows(
    rows: Sequence[SupersessionRow],
    records: Iterable[SupersessionRecord] = (),
    tenant: str | None = None,
) -> SupersessionGraph:
    """The one resolution pass. Every store, `resolve_supersession` and every reader come here.

    Deriving the maps separately is what made an earlier version wrong twice: two functions
    matching claims to targets by their own copy of the rule can disagree, and did (a normalised
    lookup against a raw dangling key, and a per-file minimum against a per-claim group). One pass
    cannot.

    How a reference finds its target, in order:

    1. **The exact root-relative path**, folded (NFC, case-insensitive, a markdown-family
       extension optional), for a reference that names a folder: `a/notes.md` picks
       `a/notes.md` out of two `notes.md` files. A bare name is never matched by path, so a
       root-level `notes.md` cannot capture `supersedes: notes` from `archive/notes.md`.
    2. **The stem** of the last segment, folded the same way.

    At either stage the claimant itself is no candidate (a self-claim is dropped here, so it can
    neither win last-row against a real claim nor make its own claimant ambiguous). Of several
    copies of ONE root-relative path (the same file indexed under two roots) the one in the
    claimant's own root wins when it is the only one there; between different paths the root is
    no evidence. Anything else left is ambiguous: none is guessed at and all are named in
    `unresolved`. A reference naming the claimant's own path, with no other candidate, is a
    self-claim; one whose stem matches only the claimant under another path is DANGLING (a moved
    file naming its old location), keyed on the raw name as written.

    `winner` is last-row-wins over the rows in scan order, including the case where one file
    claims the same target twice, so a corpus whose names were already unique and exact sees the
    same winner it always did.

    **Removed memos** (`records`, see `SupersessionRecord`). A record whose memo is still
    indexed is ignored, by source or by file per root (`_standing_records`); `tenant` names the
    upload staging root (`uploads/<tenant>/`) whose rows never count, and without it no row is
    read as an upload. A forgotten memo's claims are read as rows
    of a ghost, window and date as they were, ahead of the indexed rows. A withdrawn memo is a node
    whose own claims are void: each document claiming it is spliced onto what it claimed, through
    withdrawn targets in turn, dated by that document's claim on it.
    """
    parsed = _claim_rows(rows)
    removed = list(records)
    pairs = {(file, source) for file, _s, _w, source, _vf, _vu, _h in parsed if file}
    staged: set[tuple[str, str | None]] = set()
    if removed and tenant is not None:
        staged = {(file, source) for file, source in pairs if source and in_upload_staging(source, tenant)}
    live_sources = {source for _f, _s, _w, source, _vf, _vu, _h in parsed if source}
    standing = _standing_records(removed, live_sources, pairs, staged)
    ghost_rows = _ghost_rows(standing)
    index = ReferenceIndex(
        ((file, source) for file, _s, _w, source, _vf, _vu, _h in parsed if file),
        ghosts=((record.file, record.source) for record in standing),
        staged=staged,
    )
    # First, so an indexed claim on the same target is the later row and wins the primary.
    parsed = [*ghost_rows, *parsed]
    collided = index.collided
    withdrawn = {index.key(r.file, r.source) for r in standing if r.kind == WITHDRAWN_RECORD}
    claims = _read_claims(parsed, index, withdrawn)
    claimants_of = _live_claimants_of_withdrawn(claims.withdrawn_targets, claims.withdrawn_ambiguous, claims.order)
    _splice_withdrawn(withdrawn, claims.withdrawn_targets, claims.winner, claims.order, claims.when)
    _hand_over_ambiguous(claims, claimants_of)
    when = claims.when
    candidates: EdgeCandidates = {
        target: [(f, when[(target, f)]) for f in claimants] for target, claimants in claims.order.items()
    }
    # An open window holds at every instant, exactly like an unknown one, so only bounded windows
    # are kept: the map stays as small as the set of time-bounded successors.
    bounded = {
        key: window
        for key, window in claims.windows.items()
        if key not in claims.unknown and window != (None, None)
    }
    return SupersessionGraph(
        claims.winner,
        frozenset(claims.unresolved),
        candidates,
        bounded,
        collided,
        {claimant: tuple(refs) for claimant, refs in claims.ambiguous_claims.items()},
        index,
    )


_ClaimRow = tuple[str | None, str | None, datetime | None, str | None, object, object, bool]


def _ghost_rows(standing: Sequence[SupersessionRecord]) -> list[_ClaimRow]:
    """The claims of each removed memo still standing, read as rows of a ghost of it."""
    ghost_rows: list[_ClaimRow] = []
    for record in standing:
        windowed = record.kind == FORGOTTEN_RECORD
        if not record.claims:
            ghost_rows.append((record.file, None, None, record.source, None, None, False))
        for target, first, valid_from, valid_until in record.claims:
            ghost_rows.append((record.file, target, first, record.source, valid_from, valid_until, windowed))
    return ghost_rows


@dataclass
class _Claims:
    """What one pass over the claim rows found, before withdrawn memos are spliced out."""

    windows: dict[str, Window] = field(default_factory=dict)
    unknown: set[str] = field(default_factory=set)
    winner: dict[str, str] = field(default_factory=dict)
    unresolved: set[str] = field(default_factory=set)
    ambiguous_claims: dict[str, list[str]] = field(default_factory=dict)
    order: dict[str, list[str]] = field(default_factory=dict)
    when: dict[tuple[str, str], datetime | None] = field(default_factory=dict)
    withdrawn_targets: dict[str, list[str]] = field(default_factory=dict)
    withdrawn_ambiguous: dict[str, list[tuple[str, tuple[str, ...]]]] = field(default_factory=dict)


def _read_claims(parsed: Sequence[_ClaimRow], index: ReferenceIndex, withdrawn: set[str]) -> _Claims:
    """Every claim row matched to its target, in scan order: last row wins the primary."""
    identity = index.key
    match = index.match
    claims = _Claims()
    withdrawn_targets = claims.withdrawn_targets
    withdrawn_ambiguous = claims.withdrawn_ambiguous
    windows = claims.windows
    unknown = claims.unknown
    winner = claims.winner
    unresolved = claims.unresolved
    ambiguous_claims = claims.ambiguous_claims
    order = claims.order
    when = claims.when

    for file, supersedes, first_indexed, source, valid_from, valid_until, has_window in parsed:
        if not file or not supersedes:
            continue
        claimant = identity(file, source)
        if has_window:
            window = parse_window(valid_from, valid_until)
            if window is None or windows.get(claimant, window) != window:
                # Unparseable, or two rows of one document disagreeing: unknown, so its edges
                # keep applying at every instant.
                unknown.add(claimant)
            else:
                windows[claimant] = window
        kind, found = match(supersedes, claimant)
        if kind == "self":
            continue
        if claimant in withdrawn:
            _keep_withdrawn_claim(claimant, kind, found, supersedes, withdrawn_targets, withdrawn_ambiguous)
            continue
        if kind == "ambiguous":
            # Ambiguous: don't guess, but don't stay silent either. Dropping the edge alone would
            # leave the (possibly superseded) memories looking perfectly `ok`, which is the same
            # wrong answer the trust layer exists to prevent. Naming them lets the read path fail
            # closed and tell the operator what to fix.
            unresolved.update(found)
            claimed = ambiguous_claims.setdefault(claimant, [])
            if supersedes not in claimed:
                claimed.append(supersedes)
            continue
        if kind == "resolved":
            key = found[0]
        else:
            # Dangling: key on the raw name as written. Normalisation exists to make MATCHING
            # tolerant of how humans spell a reference; this key matches no indexed file either
            # way, so it keeps the author's form rather than inventing a normalised one.
            key = _dangling_key(supersedes)
            if key == claimant:
                continue
        winner[key] = claimant  # last row wins, exactly as before
        slot = order.setdefault(key, [])
        if claimant in slot:
            slot.remove(claimant)
        slot.append(claimant)
        pair = (key, claimant)
        if pair in when:
            prev = when[pair]
            # An undated row makes the whole claim undated. Fail closed: unknown age keeps
            # demoting rather than silently reviving a memory the corpus marks as stale.
            when[pair] = (
                min(prev, first_indexed) if prev is not None and first_indexed is not None else None
            )
        else:
            when[pair] = first_indexed
    return claims


def _keep_withdrawn_claim(
    claimant: str,
    kind: str,
    found: Sequence[str],
    supersedes: str,
    withdrawn_targets: dict[str, list[str]],
    withdrawn_ambiguous: dict[str, list[tuple[str, tuple[str, ...]]]],
) -> None:
    # Void: what it claimed is kept only as where its own claimants are spliced to, an
    # ambiguous or dangling claim as much as a resolved one.
    if kind == "resolved":
        withdrawn_targets.setdefault(claimant, []).append(found[0])
    elif kind == "ambiguous":
        withdrawn_ambiguous.setdefault(claimant, []).append((supersedes, tuple(found)))
    else:
        dangling = _dangling_key(supersedes)
        if dangling != claimant:
            withdrawn_targets.setdefault(claimant, []).append(dangling)


def _live_claimants_of_withdrawn(
    withdrawn_targets: Mapping[str, list[str]],
    withdrawn_ambiguous: Mapping[str, list[tuple[str, tuple[str, ...]]]],
    order: Mapping[str, list[str]],
) -> dict[str, list[str]]:
    """The live claimants of each withdrawn memo with an ambiguous claim, read before the splice."""
    # A withdrawn claimant's claim is in `withdrawn_targets`, never in `order`, so the live
    # claimants of a withdrawn memo reached only through other withdrawn ones are found by walking
    # back up that chain (D -> withdrawn C -> withdrawn A leaves D holding A's ambiguity).
    withdrawn_claimants: dict[str, list[str]] = {}
    for withdrawn_claimant, its_targets in withdrawn_targets.items():
        for target in its_targets:
            withdrawn_claimants.setdefault(target, []).append(withdrawn_claimant)
    claimants_of: dict[str, list[str]] = {}
    for key in withdrawn_ambiguous:
        live: list[str] = []
        seen = {key}
        stack = [key]
        while stack:
            memo = stack.pop()
            live.extend(claimant for claimant in order.get(memo, ()) if claimant not in live)
            for withdrawn_claimant in withdrawn_claimants.get(memo, ()):
                if withdrawn_claimant not in seen:
                    seen.add(withdrawn_claimant)
                    stack.append(withdrawn_claimant)
        claimants_of[key] = live
    return claimants_of


def _hand_over_ambiguous(state: _Claims, claimants_of: Mapping[str, list[str]]) -> None:
    """Give each withdrawn memo's ambiguous claim to its live claimants, in place."""
    withdrawn_ambiguous = state.withdrawn_ambiguous
    unresolved = state.unresolved
    ambiguous_claims = state.ambiguous_claims
    for key, claims in withdrawn_ambiguous.items():
        # The withdrawn memo's claimants take over its ambiguous claim: its candidates stay
        # unresolved, so the read path still fails closed. Unclaimed, it simply goes.
        for claimant in claimants_of[key]:
            for reference, candidates_of_claim in claims:
                unresolved.update(candidates_of_claim)
                refs = ambiguous_claims.setdefault(claimant, [])
                if reference not in refs:
                    refs.append(reference)


def _splice_withdrawn(
    withdrawn: set[str],
    targets: Mapping[str, list[str]],
    winner: dict[str, str],
    order: dict[str, list[str]],
    when: dict[tuple[str, str], datetime | None],
) -> None:
    """Move every claim on a withdrawn memo onto what that memo claimed, in place.

    In A -> B -> C with B withdrawn, C claimed B, so C now claims A, dated by its claim on B. A
    withdrawn memo's targets are followed through other withdrawn ones (withdrawing B and C in
    A -> B -> C -> D leaves D claiming A), without recursion and without looping on a cycle. A
    claimant that already claims the target keeps its own claim and date.
    """
    for key in sorted(withdrawn):
        claimants = order.pop(key, [])
        winner.pop(key, None)
        if not claimants:
            continue
        resolved: list[str] = []
        seen = {key}
        stack = list(reversed(targets.get(key, ())))
        while stack:
            target = stack.pop()
            if target in seen:
                continue
            seen.add(target)
            if target in withdrawn:
                stack.extend(reversed(targets.get(target, ())))
            else:
                resolved.append(target)
        for target in resolved:
            slot = order.setdefault(target, [])
            for claimant in claimants:
                if claimant == target or claimant in slot:
                    continue
                slot.append(claimant)
                when[(target, claimant)] = when.get((key, claimant))
            if slot:
                winner[target] = slot[-1]
            else:
                order.pop(target, None)


def resolve_supersession(
    rows: list[tuple[str | None, str | None]],
) -> tuple[dict[str, str], frozenset[str]]:
    """Build the superseded -> superseding map from ``(file, supersedes)`` rows.

    ``file`` is a root-relative path; ``supersedes`` names its target by path or by name, and is
    matched by the rule `_resolve_rows` states (changed 2026-10-21): a reference naming a folder
    by its folded path first, then any reference by its folded stem, the claimant never its own
    candidate. One candidate resolves to its root-relative path; none leaves the raw name as a
    DANGLING key (nothing to disambiguate, and dropping it would silently discard a claim on a
    document since removed); several are AMBIGUOUS, not guessed at, and are returned in
    ``unresolved`` so the read path can fail closed on them.

    These rows carry no source, so no path collides across roots here: keys and values are
    root-relative paths (or the raw name for a dangling claim), and ``unresolved`` holds
    root-relative paths.

    Pure and DB-free so the resolution rule can be unit-tested without a database.

    A thin projection of `resolve_supersession_candidates`, deliberately: the resolution rule
    lives in exactly one place so the winner map and the candidate map cannot drift apart.
    """
    winner, unresolved, _candidates = _resolve_rows([(f, s, None) for f, s in rows]).parts()
    return winner, unresolved
