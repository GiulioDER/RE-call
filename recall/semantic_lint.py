"""Write-time SEMANTIC lint: catch the supersession edge you *forgot* to write.

The static `recall lint` verifies edges that exist (dangling / cycle / version-sibling). It is
structurally blind to the failure that actually hurts — the MISSING edge: a new memo that is
really about a prior settled decision but never declares `supersedes:`. That relation is not in
the frontmatter, it is in the meaning, so no syntactic check can see it. Retrieval can.

Semantic lint builds a temporary PostgreSQL table and indexes the selected corpus with the
chosen embedder. It searches with each memo's text and reports advisory candidates based on
cosine similarity, closed-decision wording, and existing supersession links. Review each
candidate before adding a link. The lint check does not apply the serving trust gate.

Honest limits (measured, not hidden):
- The similarity threshold inherits FINDINGS §2 — it does NOT transfer across embedders, so it
  must be calibrated per model. The cost asymmetry is friendly though: a false positive is a
  keystroke to dismiss, a false negative is a silent orphan, so tune it LOOSE and over-surface.
- "closed decision" is detected from the memo's own prose (a settled-status marker or closure
  wording). A fresh memo you are committing is typically unmarked, which conveniently orients
  the check: it flags the settled PRIOR, not the new memo. Requires the DB (opt-in), unlike the
  pure-filesystem `recall lint`.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from recall.cache import default_cache
from recall.embeddings import Embedder
from recall.document import parse_document
from recall.frontmatter import supersedes_targets
from recall.index import Indexer, chunk_text
from recall.lint import CLOSURE_MARKERS, DEFAULT_GLOB
from recall.retriever import DEFAULT_CANDIDATE_K, HybridRetriever
from recall.store import PgVectorStore
from recall.supersession import reference_stem_key

#: A memo reads as a settled decision (something a new related memo should reference) when its
#: body carries a decision-status marker. An OPEN investigation is deliberately excluded — a
#: live hypothesis legitimately coexists with a fresh related memo and is not a missing edge.
_DECISION_STATUS = re.compile(
    r"\bstatus:\s*(adopted|closed|superseded|replaced|deprecated|obsolete|falsified|"
    r"rejected|decided|abandoned)\b",
    re.IGNORECASE,
)


#: Below any real cosine (which lies in [-1, 1]); the "no score yet, anything wins" floor.
_NO_SCORE = float("-inf")


def is_closed_decision(body: str) -> bool:
    """True if the memo body reads as a settled decision (status marker or closure prose)."""
    return bool(_DECISION_STATUS.search(body) or CLOSURE_MARKERS.search(body))


@dataclass(frozen=True)
class ChainCandidate:
    name: str            # basename of a retrieved prior memo
    cosine: float        # dense cosine of the prior memo to the new memo
    is_closed_decision: bool


@dataclass(frozen=True)
class UnlinkedChain:
    new_memo: str        # the memo being committed
    prior: str           # the unreferenced closed decision it is highly similar to
    cosine: float


def find_unlinked_chains(
    new_memo: str, supersedes: set[str], candidates: list[ChainCandidate], threshold: float
) -> list[UnlinkedChain]:
    """Pure core: which retrieved candidates are unlinked chains for `new_memo`.

    A candidate is flagged when it is a closed decision, scores at/above the threshold, is not
    the memo itself, and is not already referenced by the memo. Highest similarity first.
    """
    # Compare in the normalised space: a memo that writes `supersedes: [[prior]]` or omits the
    # `.md` IS linked, and flagging it as an unlinked chain would be a false positive. Every
    # declared edge in a real 792-memo corpus was written in one of those forms. Folded the way
    # every supersession reader matches (`recall.supersession`), case and NFC included.
    linked = {reference_stem_key(s) for s in supersedes}
    out = [
        UnlinkedChain(new_memo, c.name, c.cosine)
        for c in candidates
        if c.name != new_memo
        and reference_stem_key(c.name) not in linked
        and c.is_closed_decision
        and c.cosine >= threshold
    ]
    out.sort(key=lambda u: u.cosine, reverse=True)
    return out


def semantic_lint(
    dsn: str, embedder: Embedder, corpus_dir: str | Path, threshold: float,
    glob: str = DEFAULT_GLOB, k: int = 10,
) -> list[UnlinkedChain]:
    """Sweep a corpus: for each memo, retrieve and report unreferenced high-similarity closed
    decisions (candidate missing `supersedes:` edges). Indexes into a throwaway table only when
    the corpus has an unambiguous closed decision.

    A pair already linked in EITHER direction (M references C, or C references M) is skipped —
    the chain is complete regardless of which way the edge points.
    """
    root = Path(corpus_dir)
    files = sorted(path for path in root.glob(glob) if path.is_file()) if root.is_dir() else [root]

    # Supersession references resolve by normalized stem, including across directories.
    stem_counts: dict[str, int] = {}
    for f in files:
        stem = reference_stem_key(f.name)
        stem_counts[stem] = stem_counts.get(stem, 0) + 1
    ambiguous = {stem for stem, count in stem_counts.items() if count > 1}

    supersedes: dict[str, set[str]] = {}
    closed: dict[str, bool] = {}
    body_text: dict[str, str] = {}
    self_chunks: dict[str, int] = {}
    for f in files:
        if reference_stem_key(f.name) in ambiguous:
            continue
        # `_DECISION_STATUS` matches `status:\s*superseded`, which is exactly the shape of a
        # derived block's own `status:` entry. Without this strip the machine's block would make
        # every file it touches read as a closed decision.
        document = parse_document(f.read_text(encoding="utf-8-sig"))
        meta, body = document.meta, document.human_body
        supersedes[f.name] = set(supersedes_targets(meta.get("supersedes")))
        closed[f.name] = is_closed_decision(body)
        body_text[f.name] = body
        self_chunks[f.name] = max(1, len(chunk_text(body)))

    if not any(closed.values()):
        return []

    table = "semlint_" + uuid.uuid4().hex[:8]
    store = PgVectorStore(dsn, dim=embedder.dim, table=table)
    findings: list[UnlinkedChain] = []
    try:
        store.ensure_schema()
        with default_cache(read_only=True) as cache:
            Indexer(store, embedder, cache=cache).index_path(corpus_dir, glob=glob)
        for f in files:
            name = f.name
            if reference_stem_key(name) in ambiguous:
                continue
            search_k = k + self_chunks[name]
            retr = HybridRetriever(store, embedder, candidate_k=max(DEFAULT_CANDIDATE_K, search_k))
            res = retr.search(body_text[name], k=search_k)
            best: dict[str, float] = {}  # other-file -> max dense cosine
            for h in res.hits:
                relfile = h.chunk.metadata.get("file")
                # reduce the root-relative id back to the basename this check keys on
                cname = relfile.rsplit("/", 1)[-1] if relfile else None
                if not cname or cname == name or reference_stem_key(cname) in ambiguous:
                    continue
                # skip pairs already linked either way: the chain is complete. Compared through
                # the shared folding, since a reference is written `prior`, `[[prior]]` or
                # `prior.md` and a raw comparison with the file name missed all but the last.
                if reference_stem_key(name) in {
                    reference_stem_key(t) for t in supersedes.get(cname, set())
                }:
                    continue
                if h.score > best.get(cname, _NO_SCORE):
                    best[cname] = h.score
            candidates = [
                ChainCandidate(cn, sc, closed.get(cn, False)) for cn, sc in best.items()
            ]
            findings.extend(
                find_unlinked_chains(name, supersedes.get(name, set()), candidates, threshold)
            )
    finally:
        try:
            store.drop_table()
        except Exception:  # BROAD-CATCH: fail-open
            pass  # best-effort drop of the throwaway uuid table
        finally:
            store.close()

    # Two mutually-similar unlinked closed decisions each surface the other (M->C and C->M).
    # Report each missing link once, keeping the higher-cosine direction.
    best_by_pair: dict[frozenset[str], UnlinkedChain] = {}
    for u in findings:
        key = frozenset({u.new_memo, u.prior})
        if key not in best_by_pair or u.cosine > best_by_pair[key].cosine:
            best_by_pair[key] = u
    deduped = list(best_by_pair.values())
    deduped.sort(key=lambda u: u.cosine, reverse=True)
    return deduped
