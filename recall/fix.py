"""Turn prose closure markers into declared `supersedes:` edges.

`recall lint` finds memos whose body says *"superseded by X"* / *"replaces X"* while the
frontmatter declares nothing — 60 of them in a real 792-memo corpus, against 2 declared edges.
The relation is being written; it is just written where retrieval cannot act on it.

Detection already worked. This adds the write-back, under a rule that refuses far more often
than it acts.

⚠️ **Measured on that corpus, it proposes ZERO edges.** Four survived the mechanical rules and
all four were wrong on review: one was reported speech, two superseded a *claim* or *scope*
inside their target rather than the target, and the last was hedged (`"Supersedes/augments"`) —
its author, asked directly, said *augments*. Each became a refusal. So this is a **reviewing
aid, not an automation**: it narrows 60 prose markers to the handful worth a human's attention
and declines to guess at the rest. Treat a non-empty proposal list as a question, not an answer.

The refusal rules:

**A fix is proposed only when the target is PROVABLE.** The body must name a document — as a
`[[wikilink]]`, a bare `name.md`, or a bare stem — in the same sentence as the marker, and that
name must resolve to exactly one file in the corpus. A bare `DEPRECATED` with no target is
reported as needing a human, never guessed at.

**A cue the sentence does not assert is refused**: "this never supersedes X", "if the canary
fails, this would be replaced by Y". The words and their scope are `recall.supersession_cues`,
shared with the deterministic proposal rules.

**Nothing is written that a reviewer did not pick.** `recall lint --fix` prints each proposal
with an id and the sentence it came from; `--apply` takes the ids to write, and an edge that
would close a supersession cycle is refused at the write.

**Direction follows the marker's voice**, and it decides WHICH FILE is edited:

- *"this supersedes X"* → `supersedes: X` goes on **this** memo.
- *"this is superseded by X"* → the edge belongs on **X**, because the schema has no
  `superseded_by`. Getting this backwards would declare the live memo stale and demote it
  beneath the one it replaced — the exact failure the trust layer exists to prevent, caused by
  the tool meant to fix it.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from recall import confinement
from recall.atomic_write import atomic_write_bytes
from recall.document import parse_document
from recall.file_lock import wait_for_lock
from recall.frontmatter import (
    NAME_STAND_IN_MARK,
    SupersedesDeclaresNothing,
    add_supersedes_target,
    encodable_name,
    has_line_break,
    supersedes_key,
    supersedes_targets,
    writable_reference,
)
from recall.lint import (
    DEFAULT_GLOB,
    SENTENCE_LOOKBACK,
    SupersessionCycleGraph,
    corpus_files,
    corpus_frontmatter,
    prose_sections,
    sentence_around,
    cycle_refusal,
)
from recall.observability import get_logger
from recall.errors import RecallError
from recall.state_dir import STATE_DIR, make_parent
from recall.supersession_cues import _window, unasserted
from recall.supersession_references import ReferenceIndex, reference_path_key

_log = get_logger("fix")

#: Markers where the SUBJECT of the sentence supersedes the named target.
_ACTIVE = r"(?:supersedes|replaces|supercedes)"
#: Markers where the subject IS superseded by the named target — the edge goes on the target.
_PASSIVE = r"(?:superseded\s+by|superceded\s+by|replaced\s+by)"

#: A document reference. Three forms only, and each is deliberately hard to match by accident:
#:
#:   [[wikilink]]            the corpus convention
#:   some_memo_name.md       an explicit filename
#:   some_memo_2026-07-14    a bare stem, but ONLY when it carries a 20xx year
#:
#: Everything looser was tried against the real corpus and produced garbage. Single brackets
#: match markdown checkboxes (`[x]`, `[ ]`) and ordinary prose asides; backticks match inline
#: code, which these memos are full of — one match captured a 600-character paragraph, another
#: `curate_wallets.wallet_weight = clamp(...)`. None of it could ever resolve to a file, so
#: nothing unsafe was written, but the SKIP list became noise no human could act on. A proposal
#: tool whose output must itself be filtered has not saved anyone any work.
_REF_FORMS = (
    r"\[\[([^\]\n]{1,120})\]\]",
    r"([A-Za-z0-9][\w\-]{5,}\.md)",
    r"([a-z][a-z0-9]*(?:[_\-][a-z0-9]+)*[_\-]20\d\d(?:[_\-]\d\d){0,2})",
)
_REF = "|".join(_REF_FORMS)

#: The references above, for MASKING only: each alternative may start only at the start of a token,
#: so a memo holding one very long token is scanned once rather than once per character. Matching
#: still uses `_REF`, whose spans start after a cue and so are already anchored. Built from
#: `_REF_FORMS`, so the two cannot come to read different forms.
_REF_MASK_RE = re.compile(
    "|".join((_REF_FORMS[0], *(rf"(?<![\w\-]){form}" for form in _REF_FORMS[1:]))),
    re.IGNORECASE,
)
_PASSIVE_RE = re.compile(
    rf"(?P<marker>{_PASSIVE})[^\n.;]{{0,40}}?(?:{_REF})", re.IGNORECASE
)
_ACTIVE_RE = re.compile(
    rf"\b(?P<marker>{_ACTIVE})[^\n.;]{{0,40}}?(?:{_REF})", re.IGNORECASE
)


class UnreadableMemo(ValueError, RecallError):
    """`apply_proposal` was pointed at a memo it will not rewrite, and said which and why."""


class SupersessionCycle(UnreadableMemo):
    """The memo reads fine, but the edge would close a supersession cycle.

    A subclass, so every caller that reports `UnreadableMemo` as SKIP still does, and a library
    caller can tell this refusal from an encoding one without reading the message.
    """


#: Hex digits of a proposal id: the ten `recall lint --fix` prints and `--apply` takes back.
PROPOSAL_ID_HEX_DIGITS = 10


@dataclass(frozen=True)
class Proposal:
    """One edge to declare. `edit_file` is the memo that gains `supersedes: <target>`."""

    edit_file: str      # root-relative path of the file to modify
    target: str         # value to write for `supersedes:`
    evidence_file: str  # the memo whose prose stated the relation
    evidence: str       # the sentence that states it, on one line, cut to `_EVIDENCE_LIMIT`
                        # characters around the cue when longer, so a human can judge it

    @property
    def id(self) -> str:
        """The name `recall lint --fix --apply` selects this edge by.

        Derived from the edge AND the sentence a reviewer read, not from a position in the list,
        so an id taken from a dry run cannot select a different edge once the corpus has moved:
        a memo added in between renumbers a list, and an edited sentence changes the id. It
        hashes `evidence` as shown, so re-wrapping the sentence, or editing a long one outside
        the excerpt shown, leaves the id as it was.
        """
        joined = "\0".join((self.edit_file, self.target, self.evidence_file, self.evidence))
        digest = hashlib.sha256(joined.encode("utf-8", "surrogatepass")).hexdigest()
        return digest[:PROPOSAL_ID_HEX_DIGITS]


@dataclass(frozen=True)
class Unfixable:
    """A closure marker whose target could not be proved. Reported, never guessed."""

    file: str
    reason: str


#: Filenames that catalogue other memos rather than making a claim of their own.
_INDEX_NAMES = ("index", "memory", "readme", "gates_table", "toc")


def _is_index(rel: str) -> bool:
    """True for a catalogue file — one that lists memos instead of superseding one."""
    stem = supersedes_key(rel).lower()
    return any(stem == n or stem.endswith(f"_{n}") or stem.startswith(f"{n}_")
               for n in _INDEX_NAMES)


def _first_ref(match: re.Match[str]) -> str | None:
    """The document reference in a marker match.

    Skips group 1, which is the named `marker` group — the verb phrase itself is never the
    reference, and returning it would propose an edge onto a file called "Supersedes".
    """
    for group in match.groups()[1:]:
        if group:
            return str(group).strip()
    return None


#: Words that mean the SUBJECT of the marker is some other document, so the sentence is
#: reporting a relation rather than declaring this memo's own.
_OTHER_DOC = re.compile(
    r"\[\[[^\]\n]+\]\]|\b[\w\-]{6,}\.md\b|\b(?:memo|doc|document|note|entry|file|index)s?\b",
    re.IGNORECASE,
)
_SUBJECT_MASK_RE = re.compile(
    f"{_REF_MASK_RE.pattern}|{_OTHER_DOC.pattern}", re.IGNORECASE
)
#: "supersedes the <noun> in X" — a part of X, not X.
_PARTIAL_SCOPE = re.compile(r"\bthe\b.+\bin\b", re.IGNORECASE | re.DOTALL)
#: Clause boundaries; the subject of a marker lives after the nearest one.
_CLAUSE_END = (".", ";", ":", "\n", "—", "-")


def _is_reported_speech(body: str, marker_start: int) -> bool:
    """True when the marker's subject is ANOTHER document, not the memo being read.

    Real corpus shape (nouns replaced):

        First annotations: cache closure memo supersedes `project_cache_warmup_2026-06-24`

    The subject of "supersedes" is *the cache closure memo*. Attributing the claim to the document
    that merely NARRATES it invented a second, false claimant for an edge another memo already
    declares correctly — the worst kind of false positive, because it looks authoritative.
    """
    # The clause end is looked for in the `SENTENCE_LOOKBACK` characters behind the marker first,
    # so a memo with many cues is read once rather than once per cue; failing that, all of it.
    # Reference punctuation belongs to the subject, not to the surrounding clause.
    window = _window(body, marker_start, marker_start, _SUBJECT_MASK_RE, ())
    if window is None:
        return True
    offset, masked = window
    marker = marker_start - offset
    lo = max(0, marker - SENTENCE_LOOKBACK)
    near = masked[lo:marker]
    cut = max((near.rfind(c) for c in _CLAUSE_END), default=-1)
    if cut >= 0:
        cut += lo
    elif lo:
        cut = max((masked.rfind(c, 0, lo) for c in _CLAUSE_END), default=-1)
    # Searched in place: the character before `cut + 1` is a clause end, never a word character,
    # so `\b` there reads as it did at the start of the sliced head.
    return bool(_OTHER_DOC.search(body, offset + cut + 1, marker_start))


#: Qualifiers that weaken the claim from "replaces" to "relates to".
_HEDGE_WORDS = (
    "partially", "partly", "largely", "mostly", "arguably", "effectively", "broadly", "possibly",
)
_HEDGE_BEFORE = re.compile(rf"\b(?:{'|'.join(_HEDGE_WORDS)})\s+$", re.IGNORECASE)
#: The longest hedge word, which bounds how far before the whitespace a hedge can begin.
_HEDGE_WORD_MAX = max(len(word) for word in _HEDGE_WORDS)
#: "supersedes/augments X", "supersedes or augments X" — the author declined to commit.
_HEDGE_AFTER = re.compile(r"^\s*(?:/|\bor\b)\s*\w+", re.IGNORECASE)


def _is_hedged(body: str, marker_start: int, after: str) -> bool:
    """True when the author qualified the claim rather than making it.

    From the real corpus: `"Supersedes/augments [[feedback_ci_green_constraints_2026-06-22]]"`.
    Asked directly, the author's answer was **augments** — the slash was doing real work. An
    augmenting memo does not replace its predecessor, and declaring the edge would demote a memo
    that is still current.

    A hedge is the author saying they are not sure. Resolving it for them is exactly the kind of
    confident wrong answer this project exists to avoid.
    """
    return bool(_hedged_before(body, marker_start) or _HEDGE_AFTER.match(after))


def _hedged_before(body: str, marker_start: int) -> bool:
    """`_HEDGE_BEFORE` against ``body[:marker_start]``, read from the hedge word on.

    A match ends in the whitespace run that ends at the marker and begins at the word before that
    run, at most `_HEDGE_WORD_MAX` characters long, so it is searched from there rather than from
    the start of the memo; `\\b` and `$` read the same in place as on the slice.
    """
    run = marker_start
    while run and body[run - 1].isspace():
        run -= 1
    return bool(_HEDGE_BEFORE.search(body, max(0, run - _HEDGE_WORD_MAX), marker_start))


def _is_partial_scope(between: str) -> bool:
    """True for "supersedes the <noun> in X" — X's *claim* or *scope*, not X itself.

    Real corpus: "Supersedes the *inferred* "cold start" claim in [[...]]" and "Supersedes the scope
    in [[...]]". Declaring `supersedes:` there would demote the WHOLE predecessor and lose
    everything else it holds, when only one part of it was replaced.
    """
    return bool(_PARTIAL_SCOPE.search(between))


def _accept(body: str, m: re.Match[str]) -> str | None:
    """The reference this match declares, or None when the sentence does not declare one."""
    ref = _first_ref(m)
    if not ref:
        return None
    if _is_reported_speech(body, m.start()):
        return None
    marker_end = m.end("marker")
    ref_start = min(m.start(g) for g in range(2, (m.lastindex or 1) + 1) if m.group(g))
    between = body[marker_end:ref_start]
    if _is_hedged(body, m.start(), between) or _is_partial_scope(between):
        return None
    # "This never supersedes [[x]]" and "if the canary fails, this would be replaced by [[y]]"
    # name the relation without asserting it. Both were proposed, and an applied edge demotes the
    # memo it names, so a negated or conditional cue goes back to a human like a hedged one.
    if unasserted(body, (m.start("marker"), marker_end), (ref_start, m.end()), _REF_MASK_RE):
        return None
    return ref


#: The longest evidence sentence shown whole; a longer one is cut around the cue.
_EVIDENCE_LIMIT = 400


def _evidence(body: str, m: re.Match[str]) -> str:
    """The sentence holding the match, on one line, so a reviewer judges the claim and not a name.

    The dry run printed only the reference, so "This never supersedes [[x]]" was reviewed as
    "x". Whitespace is collapsed because memos wrap their prose.
    """
    sentence = " ".join(sentence_around(body, m.start(), m.end()).split())
    if len(sentence) <= _EVIDENCE_LIMIT:
        return sentence
    at = max(sentence.find(" ".join(m.group(0).split())), 0)
    start = max(0, at - _EVIDENCE_LIMIT // 2)
    end = min(len(sentence), start + _EVIDENCE_LIMIT)
    return ("…" if start else "") + sentence[start:end] + ("…" if end < len(sentence) else "")


def _edges_with_evidence(
    body: str,
    reference_key: Callable[[str], tuple[str, str] | str] = supersedes_key,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """`extract_edges`, with the sentence that states each edge beside its reference."""
    active: list[tuple[str, str]] = []
    passive: list[tuple[str, str]] = []
    for prose in prose_sections(body):
        active.extend((r, _evidence(prose, m)) for m in _ACTIVE_RE.finditer(prose) if (r := _accept(prose, m)))
        passive.extend((r, _evidence(prose, m)) for m in _PASSIVE_RE.finditer(prose) if (r := _accept(prose, m)))
    # "superseded by X" also matches the active pattern's bare "supersede" stem in some
    # phrasings; passive wins, since its voice is the more specific reading.
    passive_keys = {reference_key(p) for p, _evidence_text in passive}
    active = [(a, e) for a, e in active if reference_key(a) not in passive_keys]
    return active, passive


def extract_edges(body: str) -> tuple[list[str], list[str]]:
    """``(actively_supersedes, superseded_by)`` document references named in `body`.

    Pure and file-free so the direction rule — the part that would silently invert the
    supersession graph if wrong — is testable on strings alone.
    """
    active, passive = _edges_with_evidence(body)
    return [r for r, _e in active], [r for r, _e in passive]


@dataclass(frozen=True)
class _Declarations:
    """What `propose_fixes` reads from a corpus before it judges a single edge."""

    index: ReferenceIndex
    selected: set[str]
    #: Resolved predecessors already declared by each memo.
    existing: dict[str, set[tuple[str, str]]]
    #: Memos carrying `supersedes:` with no reference, which is a human saying "supersedes
    #: nothing". Filling that in is the human's call, never this tool's.
    declares_nothing: set[str]
    #: Each readable memo's human body, in corpus order.
    bodies: dict[str, str]


def _repair_files(root: Path, glob: str) -> tuple[dict[Path, Path], dict[Path, str]]:
    """Select authors with the requested glob and resolve names in the full repair corpus."""
    selected = dict(corpus_files(root, glob))
    defaults = dict(corpus_files(root, DEFAULT_GLOB)) if glob != DEFAULT_GLOB else {}
    names = defaults.keys() | selected.keys()
    is_directory = root.is_dir()
    return selected, {f: f.relative_to(root).as_posix() if is_directory else f.name for f in sorted(names)}


def _reference_identity(index: ReferenceIndex, reference: str, claimant: str) -> tuple[str, str]:
    status, matches = index.match(reference, claimant)
    return (status, matches[0]) if status == "resolved" else (status, reference_path_key(reference))


def _read_declarations(path: str | Path, glob: str) -> _Declarations:
    """Read selected memos while keeping all admitted paths in the reference index."""
    root = Path(path)
    files, rel = _repair_files(root, glob)
    index = ReferenceIndex((name, None) for name in rel.values())

    existing: dict[str, set[tuple[str, str]]] = {}
    declares_nothing: set[str] = set()
    bodies: dict[str, str] = {}
    for f, resolved in files.items():
        try:
            document = parse_document(resolved.read_text(encoding="utf-8-sig"))
            meta, body = document.meta, document.human_body
        except (UnicodeDecodeError, OSError):
            continue
        bodies[rel[f]] = body
        if "supersedes" in meta:
            declared = supersedes_targets(meta["supersedes"])
            if declared:
                existing[rel[f]] = {_reference_identity(index, item, rel[f]) for item in declared}
            else:
                declares_nothing.add(rel[f])
    return _Declarations(index, {rel[f] for f in files}, existing, declares_nothing, bodies)


def propose_fixes(
    path: str | Path, glob: str = DEFAULT_GLOB
) -> tuple[list[Proposal], list[Unfixable]]:
    """Scan a corpus and return the edges that can be declared, plus what needs a human."""
    corpus = _read_declarations(path, glob)
    proposals: list[Proposal] = []
    unfixable: list[Unfixable] = []
    seen: set[tuple[str, str]] = set()
    #: Edges parked because their value would split the written line. Keyed by the dedup pair AND
    #: the source memo: the pair is what decides suppression below, and the source is what keeps
    #: two DIFFERENT malformed files from collapsing into one report. Keying on the pair alone
    #: named only the first of them, so the operator renamed it, re-ran, and only then learned of
    #: the second — N bad files costing N runs to surface. `setdefault` still collapses repeats
    #: of one source naming the same edge twice, which is the case that is genuinely one report.
    refused: dict[tuple[tuple[str, str], str], tuple[str, str, str]] = {}

    for name, body in corpus.bodies.items():
        if _is_index(name):
            # An index ENUMERATES closed decisions; it does not supersede them. On the real
            # corpus `closed_hypotheses_index.md` listing an archived memo was read as
            # "the archive supersedes the index" — syntactically valid, semantically backwards.
            continue
        def reference_key(reference: str) -> tuple[str, str]:
            return _reference_identity(corpus.index, reference, name)

        active, passive = _edges_with_evidence(body, reference_key)
        if not active and not passive:
            continue
        for ref, edit_file, target_name, evidence in (
            [(r, name, r, e) for r, e in active] + [(r, None, r, e) for r, e in passive]
        ):
            edge = _writable_edge(corpus, name, ref, edit_file, target_name, unfixable)
            if edge is None:
                continue
            writer, value, predecessor = edge
            pair = (writer, predecessor)
            if pair in seen:
                continue
            if has_line_break(value):
                # DEFERRED, not decided here. `insert_frontmatter_line` refuses this too, but a
                # raise at WRITE time is met halfway through the apply loop, once earlier memos
                # have already been rewritten, so the refusal has to be reportable by the dry run
                # like every other one here.
                #
                # It cannot be decided inline, in either position. Reported before the dedup it
                # fires for a second spelling of an edge this same run declares correctly.
                # Reported after it, without joining
                # `seen`, the same edge is reported once per spelling AND can be reported
                # alongside the very proposal that declares it correctly — which prints SKIP for
                # a memo the next line then writes to. Adding it to `seen` is not the fix either:
                # that suppresses the correct proposal whenever the bad spelling is iterated
                # first. `bodies` follows `sorted(root.glob(...))`, so which spelling comes first
                # is stable but arbitrary — inline would be right for one of the two orders and
                # wrong for the other, which is not a property worth resting on.
                #
                # So the pair is parked and judged once the loop knows every edge it could
                # declare. The predicate is imported rather than restated, so the reporter and
                # the writer cannot drift apart.
                #
                # `name`, not `writer`, is the file reported: in the passive direction the value
                # IS the source memo's own path and `writer` is the innocent memo it would be
                # written into, so blaming `writer` sends the operator to the one file they
                # cannot fix. Same subject as the refusal above at `names {ref!r}`.
                refused.setdefault((pair, name), (name, value, writer))
                continue
            seen.add(pair)
            proposals.append(Proposal(writer, value, name, evidence))
    for (pair, _source_key), (source, value, writer) in refused.items():
        if pair in seen:
            continue  # another spelling of this same edge was declared correctly
        unfixable.append(Unfixable(
            source,
            f"names {value!r}, which contains a line break; it would be written into {writer}",
        ))
    return proposals, unfixable


def _writable_edge(
    corpus: _Declarations, name: str, ref: str, edit_file: str | None, target_name: str,
    unfixable: list[Unfixable],
) -> tuple[str, str, str] | None:
    """The (writer, value, predecessor) the reference `ref` in `name` declares, else None.

    None when the edge cannot be written: a refusal a human must see is added to `unfixable`
    first, and a self reference, which lint reports separately, is dropped silently.
    """
    status, candidates = corpus.index.match(ref, name)
    if status == "self":
        return None  # lint reports it separately
    if status != "resolved":
        reason = (
            f"names {ref!r}, which matches {len(candidates)} files in the corpus"
            if status == "ambiguous" else f"names {ref!r}, which is not a file in the corpus"
        )
        unfixable.append(Unfixable(name, reason))
        return None
    resolved = candidates[0]
    if resolved not in corpus.selected:
        unfixable.append(Unfixable(name, f"names {ref!r}, which is not a file selected for repair"))
        return None
    if edit_file is not None:
        writer, value, predecessor = edit_file, target_name, resolved
    else:
        # Passive voice: the OTHER file is the one that supersedes this memo, so the
        # value is THIS memo's own corpus path. That makes this the only branch whose
        # value is a corpus NAME rather than a reference read out of a body this
        # package has already decoded as UTF-8, and so the only one that needs the
        # boundary the sibling commands share. A POSIX filename is bytes: one that is
        # not valid UTF-8 arrives as a lone surrogate through `Path.glob`, and
        # `insert_frontmatter_line` encodes the value as UTF-8 — which raised out of
        # the apply loop, uncaught, after earlier memos in the same run had already
        # been rewritten. `writer` is a path this package OPENS, so it stays exactly as
        # the filesystem handed it over.
        writer, predecessor = resolved, name
        encoded_name = encodable_name(name)
        value = writable_reference(encoded_name)
        if corpus.index.match(value, writer) != ("resolved", [predecessor]):
            value = encoded_name
        if NAME_STAND_IN_MARK in value:
            unfixable.append(Unfixable(
                name,
                f"has a name that is not valid UTF-8, so the edge {writer} would "
                f"declare names a file no reader of the corpus resolves. Rename it "
                f"first; the edge can be declared once it has a name a memo can hold",
            ))
            return None
        if corpus.index.match(value, writer) != ("resolved", [predecessor]):
            unfixable.append(Unfixable(
                name, f"cannot declare this edge in {writer}: {value!r} does not resolve to this memo",
            ))
            return None
    if writer in corpus.declares_nothing:
        unfixable.append(Unfixable(
            writer,
            "declares `supersedes:` with no reference, which says it supersedes "
            "nothing — refusing to overwrite",
        ))
        return None
    if ("resolved", predecessor) in corpus.existing.get(writer, ()):
        # This exact edge is already declared: nothing to propose, but reported, so
        # re-running after an apply shows the edge rather than silently dropping it.
        unfixable.append(Unfixable(writer, f"already declares supersedes: {value!r}"))
        return None
    return writer, value, predecessor


def apply_proposal(root: Path, p: Proposal, *, glob: str = DEFAULT_GLOB) -> None:
    """Insert `supersedes: <target>` into `p.edit_file`'s frontmatter, preserving everything else.

    Rewrites only the frontmatter block: a file without one gains a minimal block above its
    existing content, and a file with one keeps its other keys, order and body BYTE FOR BYTE.

    That last part was a false claim for a long time. This decoded `utf-8-sig` and wrote `utf-8`,
    which drops a Windows-authored memo's BOM — one `parse_frontmatter` tolerates precisely
    because editors add it — and split on ``"\\n"``, which normalised every line ending in the
    file. Both are invisible to a test that reads back through `read_text`, which is why they
    survived a 28-test suite. The insertion now goes through `recall/frontmatter.py`, so the two
    writers of the user's own memos and the parser that reads them share one definition of a line
    and one of a leading BOM.

    It now also shares the parser's definition of WHETHER a block exists at all. A leading
    horizontal rule is not frontmatter, and the old write path scanned forward for the next
    ``---`` anyway, inserted `supersedes:` into the middle of the author's prose, and then
    caused that inserted key to parse as frontmatter on the next read. `insert_frontmatter_line`
    now asks `frontmatter_span`, so a thematic-break opening gets a real block prepended above it
    rather than being edited in place.

    Invalid target spellings and paths the corpus cannot admit raise `UnreadableMemo`, which
    the CLI reports as SKIP. Both checks run before reading the memo to rewrite.

    Two checks, because the two spellings of one unnamable file need different sentences. A raw
    surrogate is what `insert_frontmatter_line` cannot encode. A stand-in encodes perfectly and
    resolves for nobody, and it is the one a reviewer can hand back after reading it in a
    report, so "is not valid UTF-8" would be a false thing to say about the value in front of
    them and would name nothing they could act on.

    Last, an edge that would close a supersession cycle is refused with `SupersessionCycle`, before
    the write rather than as a `recall lint` error after it. The cycle is judged on every memo
    under `root` that `DEFAULT_GLOB` or `glob` selects: search and a plain `recall lint` read
    every memo, so a cycle through one outside a narrower `--glob` is still a cycle, and a `glob`
    that selects other files (`**/*.txt`) adds those to the graph rather than replacing it.
    """
    f, raw = _read_proposal_file(root, p)
    lock_path = _repair_lock_path(root)
    with lock_path.open("a+b") as lock_file, wait_for_lock(lock_file) as acquired:
        if not acquired:
            raise UnreadableMemo("another repair holds the corpus write lock; run again")
        _publish_checked_proposal(root, p, f, raw, glob)


def _repair_lock_path(root: Path) -> Path:
    lock_root = root if root.is_dir() else root.parent
    lock_path = confinement.confined(lock_root, Path(STATE_DIR) / "supersession.lock")
    if lock_path is None:
        raise UnreadableMemo("the supersession write lock must be within the corpus")
    make_parent(lock_path)
    return lock_path


def _read_proposal_file(root: Path, p: Proposal) -> tuple[Path, bytes]:
    if NAME_STAND_IN_MARK in p.target:
        # The marker is stripped from the message: it carries a NUL, which is there to keep two
        # names apart and not for a reviewer to read.
        raise UnreadableMemo(
            f"{p.edit_file} cannot declare supersedes: "
            f"{p.target.replace(NAME_STAND_IN_MARK, '')!r}, this corpus's stand-in for a file "
            f"whose name is not valid UTF-8, which no reader of the corpus resolves"
        )
    try:
        p.target.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise UnreadableMemo(
            f"{p.edit_file} cannot declare supersedes: {p.target!r}, which is not valid UTF-8 "
            f"({exc.reason})"
        ) from exc
    f = confinement.confined(root, p.edit_file) if root.is_dir() else root
    if f is None:
        raise UnreadableMemo(f"{p.edit_file!r} cannot be resolved within the corpus")
    raw = f.read_bytes()
    try:
        raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        # `propose_fixes` skips a file it cannot decode, so such a file never appears in
        # `existing` and its authored `supersedes:` is invisible to the overwrite refusal — but it
        # can still be the TARGET of a passive-voice marker in some other memo, and so still be
        # chosen as `edit_file`. Writing then replaces a declared edge (`parse_frontmatter` is
        # last-wins) and, because the file still will not decode next run, appends another line
        # every time. The old `read_text` raised here; keep refusing, with a message that says
        # which file and why.
        raise UnreadableMemo(f"{p.edit_file} is not valid UTF-8 ({exc.reason})") from exc
    return f, raw


def _publish_checked_proposal(root: Path, p: Proposal, f: Path, raw: bytes, glob: str) -> None:
    """Check the current corpus graph and publish the edge under the caller's write lock."""
    globs = (DEFAULT_GLOB,) if glob == DEFAULT_GLOB else (DEFAULT_GLOB, glob)
    # One admitted scan supplies both graph declarations and all names, including unreadable ones.
    documents = corpus_frontmatter(root, globs, include_unreadable=True)
    directory = root.is_dir()
    corpus = [(path.relative_to(root).as_posix() if directory else path.name, meta) for path, meta in documents]
    index = ReferenceIndex((name, None) for name, _meta in corpus)
    _publish_proposal(p, f, raw, index, lambda own, target: cycle_refusal(corpus, own, target))


def _publish_proposal(
    p: Proposal,
    f: Path,
    raw: bytes,
    index: ReferenceIndex,
    check_cycle: Callable[[str, str], str | None],
) -> bytes | None:
    target_identity = _reference_identity(index, p.target, p.edit_file)

    def same_reference(_target: str, prior: str) -> bool:
        return _reference_identity(index, prior, p.edit_file) == target_identity

    try:
        updated = add_supersedes_target(raw, p.target, same_reference=same_reference)
    except SupersedesDeclaresNothing as exc:
        raise UnreadableMemo(
            f"{p.edit_file} declares `supersedes:` with no reference — refusing to overwrite"
        ) from exc
    line = f"supersedes: {p.target}"
    if updated is None:
        _log.info("%s already declares %s", p.edit_file, line)
        return None
    refusal = check_cycle(p.edit_file, p.target)
    if refusal is not None:
        raise SupersessionCycle(f"{p.edit_file} cannot declare supersedes: {p.target!r}: " + refusal)
    # The scan above reads the whole corpus, so it is the window in which an editor, an agent or
    # a session hook can save this memo. Writing `updated` then would put back the bytes read
    # before that save; refuse instead, so the next run judges the memo as it now is.
    try:
        current = f.read_bytes()
    except OSError as exc:
        raise UnreadableMemo(
            f"{p.edit_file} could not be read again before the write ({exc.strerror or exc}); "
            f"run again"
        ) from exc
    if current != raw:
        raise UnreadableMemo(f"{p.edit_file} changed while its edge was being checked; run again")
    atomic_write_bytes(f, updated)
    _log.info("declared %s in %s", line, p.edit_file)
    return updated


# Paths are part of the fingerprint: retargeting a symlink can change both the memo
# that supplies declarations and the logical names that must receive our updates.
_FileVersion = tuple[int, int, int, int, int]
_CorpusVersions = dict[str, tuple[Path, _FileVersion | None]]


def _file_version(path: Path) -> _FileVersion | None:
    try:
        version = path.stat()
    except OSError:
        return None
    return (version.st_dev, version.st_ino, version.st_size, version.st_mtime_ns, version.st_ctime_ns)


def _corpus_versions(root: Path, globs: tuple[str, ...]) -> _CorpusVersions:
    directory = root.is_dir()
    return {
        (path.relative_to(root).as_posix() if directory else path.name): (resolved, _file_version(resolved))
        for path, resolved in corpus_files(root, globs)
    }


@dataclass
class _ProposalSnapshot:
    versions: _CorpusVersions
    graph: SupersessionCycleGraph
    complete: bool

    def record_write(self, f: Path, updated: bytes) -> bool:
        # An editor does not take this lock. Only carry forward our own verified write.
        version = _file_version(f)
        try:
            own_write = version is not None and f.read_bytes() == updated
        except OSError:
            return False
        if not own_write or _file_version(f) != version:
            return False
        text = updated.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        meta = parse_document(text).meta
        for name, (resolved, _) in self.versions.items():
            if resolved == f:
                self.graph.replace_declarations(name, meta)
                self.versions[name] = (resolved, version)
        return True


def apply_proposals(
    root: Path,
    proposals: Sequence[Proposal],
    on_skip: Callable[[Proposal, ValueError], None],
    *,
    glob: str = DEFAULT_GLOB,
) -> int:
    """Apply reviewed proposals in order and report individual refusals as they occur."""
    if not proposals:
        return 0
    if len(proposals) == 1:
        proposal = proposals[0]
        try:
            apply_proposal(root, proposal, glob=glob)
        except ValueError as exc:
            on_skip(proposal, exc)
            return 0
        return 1
    try:
        lock_path = _repair_lock_path(root)
    except ValueError as exc:
        for proposal in proposals:
            on_skip(proposal, exc)
        return 0
    with lock_path.open("a+b") as lock_file, wait_for_lock(lock_file) as acquired:
        if not acquired:
            refusal = UnreadableMemo("another repair holds the corpus write lock; run again")
            for proposal in proposals:
                on_skip(proposal, refusal)
            return 0
        return _apply_proposal_batch(root, proposals, on_skip, glob)


def _apply_proposal_batch(
    root: Path,
    proposals: Sequence[Proposal],
    on_skip: Callable[[Proposal, ValueError], None],
    glob: str,
) -> int:
    globs = (DEFAULT_GLOB,) if glob == DEFAULT_GLOB else (DEFAULT_GLOB, glob)
    snapshot: _ProposalSnapshot | None = None
    written = 0
    for proposal in proposals:
        try:
            f, raw = _read_proposal_file(root, proposal)
            versions = _corpus_versions(root, globs)
            if snapshot is None or not snapshot.complete or snapshot.versions != versions:
                # A read failure can clear without changing any file version.
                unreadable: list[Path] = []
                loaded = corpus_frontmatter(root, globs, include_unreadable=True, on_unreadable=unreadable.append)
                if _corpus_versions(root, globs) != versions:
                    raise UnreadableMemo("the corpus changed while its edge was being checked; run again")
                directory = root.is_dir()
                documents: list[tuple[str, Mapping[str, object]]] = [
                    (path.relative_to(root).as_posix() if directory else path.name, meta)
                    for path, meta in loaded
                ]
                # A path can fail confinement just during the scan, omitting a graph node
                # even if both version checks captured it.
                if versions.keys() != {name for name, _ in documents}:
                    raise UnreadableMemo("the corpus scan missed a memo while its edge was being checked; run again")
                complete = not unreadable and all(version is not None for _, version in versions.values())
                snapshot = _ProposalSnapshot(versions, SupersessionCycleGraph(documents), complete=complete)
            updated = _publish_proposal(proposal, f, raw, snapshot.graph.index, snapshot.graph.refusal)
        except ValueError as exc:
            on_skip(proposal, exc)
            continue
        if updated is not None and not snapshot.record_write(f, updated):
            snapshot = None
        written += 1
    return written
