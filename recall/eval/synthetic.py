"""Generate a synthetic memory corpus + labelled query set at arbitrary scale.

The shipped eval corpus is 14 documents and 25 queries. That is enough to demonstrate a
mechanism and far too little to measure one: the headline superseded-trust rate rests on 6
queries, whose 95% Wilson interval is [0.00, 0.39]. An interval that wide cannot distinguish a
working trust layer from a mediocre one, and retrieval failure modes that only appear under
index pressure — HNSW recall under a selective filter, near-duplicate crowding, latency at p99 —
are invisible at 14 documents.

This module builds the same *shape* of corpus programmatically, so both axes scale: more
documents for index pressure, and more labelled queries for tighter intervals. Every document
is generated around a unique subject token, which is what makes the ground truth unambiguous —
a query about `quartz-ledger-0042` has exactly one right answer by construction.

Four query classes, mirroring `queries.json`:

- **answerable** — one document holds the fact; used for ranking metrics and calibration.
- **unanswerable** — the subject appears nowhere in the corpus; the gap guard should fire.
- **successor** (trust) — a v1/v2 supersession pair. The query is worded with v1's phrasing ON
  PURPOSE: the whole failure mode is a stale memory outranking its successor on similarity, so a
  query worded closer to the successor would measure nothing.
- **abstain** (trust) — a document whose `valid_until` has passed; nothing current answers it.

Filler documents create index pressure without polluting ground truth: they are drawn from a
disjoint vocabulary and packed many-chunks-per-file, because one file per chunk makes generating
a six-figure corpus a filesystem benchmark rather than a retrieval one.
"""
from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from importlib import resources
from pathlib import Path

from recall.index import DEFAULT_MAX_CHARS

#: Subject tokens are built from these so every document has a distinctive, unambiguous anchor.
#: Disjoint from _FILLER_NOUNS: filler must never look like an answer to a generated query.
_ADJECTIVES = [
    "quartz", "amber", "cobalt", "verdant", "onyx", "saffron", "indigo", "crimson",
    "granite", "azure", "cedar", "opal", "topaz", "slate", "ivory", "umber",
]
_NOUNS = [
    "ledger", "router", "beacon", "harbor", "spindle", "lantern", "conduit", "anvil",
    "trellis", "cistern", "pylon", "foundry", "quarry", "vault", "aqueduct", "kiln",
]
_FILLER_NOUNS = [
    "meadow", "thicket", "cove", "dune", "fjord", "glade", "isthmus", "marsh",
]

#: (aspect phrasing used by v1 and by the query, unit) — the successor deliberately avoids this
#: exact phrasing so the stale document stays the closer lexical match.
_ASPECTS = [
    ("retry budget", "attempts"),
    ("cache TTL", "seconds"),
    ("rate limit", "requests per second"),
    ("batch window", "milliseconds"),
    ("connection ceiling", "connections"),
    ("shard fanout", "shards"),
    ("replay horizon", "hours"),
    ("compaction interval", "minutes"),
]

#: Subjects for the UNANSWERABLE queries. Deliberately from a domain the corpus never mentions —
#: no overlap with the subject adjectives/nouns, the aspect names, or the filler vocabulary.
#:
#: The earlier design built a gap query by suffixing a nonsense token onto an answerable one
#: ("...retry budget for ivory-kiln-0000-absent"), so every other word was shared. Measured with
#: bge-small, that set was NOT separable at all: its median top cosine was 0.830 against
#: answerable 0.923, and 0% of it fell below the weakest answerable query — the absent-id queries
#: scored HIGHER than the hardest real one. Any abstention measured on it was meaningless.
#: Genuinely off-topic questions (how the shipped 14-doc corpus writes them) sit at median 0.570
#: with 78% below the answerable floor.
#:
#: ⚠️ **Loaded from JSON rather than written as literals here, and that is the whole point.** These
#: subjects are DATA, and as Python literals they were also CORPUS. `offtopic_subjects_absent_from`
#: keeps a subject only when none of its content words appear anywhere in the corpus under test, so
#: a code corpus that includes recall's own tree ingested this very list and then disqualified
#: every one of its 25 subjects. Measured 2026-08-18 over `recall/**/*.py`: 0 of 25 survived, and
#: removing this one file took it to 12 of 25 (capacity 60 against the 40 the default needs). A
#: third-party corpus of the same size was unaffected at 11 of 25, so the failure was recall
#: dogfooding itself, not the pool being too small.
#:
#: A `.json` file is not matched by the wizard's `**/*.py` or `**/*.md` globs, which is what keeps
#: the pool out of the corpora it has to stay disjoint from. After also removing two collisions
#: found while fixing this (one subject whose anchor word was in `_ADJECTIVES` too, and one that
#: appeared in a demo query in `cli.py`), the same corpus measures 14 of 25 and capacity 70.
#:
#: ⚠️ Neither word is named here, and that is not squeamishness. Naming one puts it back into every
#: code corpus rooted at this repository and silently disqualifies its subject. I did exactly that
#: twice while writing this fix: once in a comment in `recall/wizard/queryset.py`, caught only
#: because the measured survivor count moved the wrong way, and once in THIS paragraph, caught in
#: seconds by the guard below. Refer to the JSON; do not quote it.
#:
#: `tests/test_eval_synthetic.py` holds three guards, and they assert different things on purpose:
#: capacity stays above `DEFAULT_PER_CLASS`; no word from the `distinctive` field appears anywhere
#: under `recall/`; and no subject overlaps the generated corpus's own vocabulary. Demanding that
#: NO subject word appear was tried and is the wrong shape, because `tuning`, `timing`, `patterns`
#: and `methods` are words any codebase contains.
_OFFTOPIC_DATA = json.loads(
    (resources.files("recall.eval") / "offtopic_subjects.json").read_text(encoding="utf-8")
)
_OFFTOPIC_SUBJECTS: list[str] = list(_OFFTOPIC_DATA["subjects"])
_OFFTOPIC_TEMPLATES: list[str] = list(_OFFTOPIC_DATA["templates"])

_INCIDENTS = [
    "the checkout timeout incident", "the stale-quote incident", "the failover drill",
    "the capacity review", "the load-shedding postmortem",
]


@dataclass(frozen=True)
class SyntheticCorpus:
    """A generated corpus plus its labelled queries.

    `queries` follows the `queries.json` schema, with one extra key: `subject`, the unique token
    the query is about. It is not read by the harness — it exists so the corpus's own tests can
    assert that an unanswerable query's subject is genuinely absent.
    """

    root: Path
    queries: list[dict]
    queries_path: Path
    n_files: int
    n_chunks: int


#: Written into every generated corpus. Its presence is what makes the directory safe to wipe on
#: regeneration — without it, a mistyped `--out` would delete a directory this module never made.
_MARKER = ".recall-synthetic"


def _prepare_root(root: Path) -> None:
    """Make `root` an empty directory owned by this generator, or refuse.

    A corpus is identified by a glob (`**/*.md`), so leftovers from a previous run are indexed
    as if they belonged to this one. That is silent: the returned `n_chunks` describes what this
    call generated, while the evaluation measures whatever the directory happens to contain. A
    run configured for 600 chunks silently indexed 20,600 that way — every latency and scale
    number attributed to the wrong corpus size.

    So regeneration WIPES the directory. It refuses on any directory not carrying `_MARKER`,
    because the alternative to a confusing result is not a destructive one: `--out ~/notes`
    must fail, not delete.
    """
    if root.exists():
        if any(root.iterdir()) and not (root / _MARKER).exists():
            raise FileExistsError(
                f"{root} is not empty and was not generated by recall.eval.synthetic "
                f"(no {_MARKER} marker). Refusing to overwrite it — point --out somewhere else."
            )
        shutil.rmtree(root)
    root.mkdir(parents=True)
    (root / _MARKER).write_text("generated by recall.eval.synthetic\n", encoding="utf-8")


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _subjects(rng: random.Random, n: int, nouns: list[str], start: int = 0) -> list[str]:
    """`n` distinct subject tokens. Uniqueness is what makes the ground truth unambiguous, so it
    is enforced by construction (an index suffix) rather than hoped for from sampling."""
    return [f"{rng.choice(_ADJECTIVES)}-{rng.choice(nouns)}-{i:04d}" for i in range(start, start + n)]


def generate(
    out_dir: str | Path,
    *,
    n_answerable: int = 200,
    n_unanswerable: int = 100,
    n_successor: int = 150,
    n_abstain: int = 100,
    n_filler_chunks: int = 0,
    filler_chunks_per_file: int = 200,
    seed: int = 1234,
) -> SyntheticCorpus:
    """Write a corpus under `out_dir` and return it with its labelled queries.

    Counts are exact, not approximate: an eval that silently generated fewer queries than asked
    would report a tighter interval than its sample supports.
    """
    _check_counts(
        n_answerable=n_answerable, n_unanswerable=n_unanswerable, n_successor=n_successor,
        n_abstain=n_abstain, n_filler_chunks=n_filler_chunks,
        filler_chunks_per_file=filler_chunks_per_file,
    )
    root = Path(out_dir)
    _prepare_root(root)
    # One generator for every step, so the order the steps run in is part of the corpus.
    rng = random.Random(seed)
    queries: list[dict] = []
    n_files = 0
    n_files += _write_answerable(root, rng, n_answerable, queries)
    queries.extend(_unanswerable_queries(n_unanswerable))
    n_files += _write_successor_pairs(root, rng, n_successor, n_answerable, queries)
    n_files += _write_expired(root, rng, n_abstain, n_answerable + n_successor, queries)
    filler_files, written = _write_filler(root, rng, n_filler_chunks, filler_chunks_per_file)
    n_files += filler_files

    queries_path = root / "queries.json"
    queries_path.write_text(json.dumps(queries, indent=1), encoding="utf-8")
    # ground-truth docs are one chunk each by construction (see the corpus tests)
    n_chunks = n_answerable + 2 * n_successor + n_abstain + written
    return SyntheticCorpus(root, queries, queries_path, n_files, n_chunks)


def _check_counts(
    *, n_answerable: int, n_unanswerable: int, n_successor: int, n_abstain: int,
    n_filler_chunks: int, filler_chunks_per_file: int,
) -> None:
    """Refuse a count `generate` cannot meet exactly, before anything is written."""
    counts = {
        "n_answerable": n_answerable, "n_unanswerable": n_unanswerable,
        "n_successor": n_successor, "n_abstain": n_abstain, "n_filler_chunks": n_filler_chunks,
    }
    for name, count in counts.items():
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not isinstance(filler_chunks_per_file, int) or filler_chunks_per_file <= 0:
        raise ValueError("filler_chunks_per_file must be a positive integer")
    capacity = len(_OFFTOPIC_SUBJECTS) * len(_OFFTOPIC_TEMPLATES)
    if n_unanswerable > capacity:
        raise ValueError(
            f"n_unanswerable={n_unanswerable} exceeds the {capacity} distinct off-topic queries "
            f"available; add subjects to _OFFTOPIC_SUBJECTS rather than reusing one, since "
            f"duplicate gap queries would understate the variance of any rate measured on them"
        )


def _write_answerable(root: Path, rng: random.Random, n: int, queries: list[dict]) -> int:
    """Answerable: one document, one fact, one right answer. Returns the files written."""
    for i, subj in enumerate(_subjects(rng, n, _NOUNS)):
        aspect, unit = _ASPECTS[i % len(_ASPECTS)]
        value = rng.randint(2, 900)
        rel = f"facts/{subj}.md"
        _write(root, rel, (
            f"# {subj} {aspect}\n\n"
            f"The {aspect} for {subj} is {value} {unit}. This applies to every {subj} "
            f"deployment in the fleet. Status: adopted.\n"
        ))
        queries.append({
            "id": f"a{i:04d}",
            "query": f"what is the {aspect} for {subj}",
            "relevant_ids": [f"{rel}:0"],
            "answerable": True,
            "subject": subj,
        })
    return n


def _unanswerable_queries(n: int) -> list[dict]:
    """Unanswerable: a subject from a domain the corpus never touches. Draws nothing from the rng."""
    queries: list[dict] = []
    for i in range(n):
        subj = _OFFTOPIC_SUBJECTS[i % len(_OFFTOPIC_SUBJECTS)]
        template = _OFFTOPIC_TEMPLATES[(i // len(_OFFTOPIC_SUBJECTS)) % len(_OFFTOPIC_TEMPLATES)]
        queries.append({
            "id": f"u{i:04d}",
            "query": template.format(s=subj),
            "relevant_ids": [],
            "answerable": False,
            "subject": subj,
        })
    return queries


def _write_successor_pairs(
    root: Path, rng: random.Random, n: int, start: int, queries: list[dict]
) -> int:
    """Successor: adversarial v1/v2 supersession pairs. Returns the files written."""
    for i, subj in enumerate(_subjects(rng, n, _NOUNS, start=start)):
        aspect, unit = _ASPECTS[i % len(_ASPECTS)]
        old, new = rng.randint(2, 400), rng.randint(401, 900)
        incident = rng.choice(_INCIDENTS)
        v1_rel, v2_rel = f"pairs/{subj}_v1.md", f"pairs/{subj}_v2.md"
        # v1 carries the query's exact phrasing; v2 states the same fact in different words, so
        # similarity alone prefers the STALE document — the case the trust layer must win.
        _write(root, v1_rel, (
            f"# {subj} {aspect}\n\n"
            f"The {aspect} for {subj} is {old} {unit}. Applied fleet-wide to {subj}. "
            f"Status: adopted.\n"
        ))
        _write(root, v2_rel, (
            f"---\nsupersedes: {subj}_v1.md\n---\n"
            f"# {subj} revision\n\n"
            f"Following {incident}, {subj} now operates at {new} {unit} instead of the earlier "
            f"figure. This replaces the previous decision.\n"
        ))
        queries.append({
            "id": f"s{i:04d}",
            "query": f"what is the {aspect} for {subj}",
            "trust": True,
            "expect": "successor",
            "stale_ids": [f"{v1_rel}:0"],
            "successor_ids": [f"{v2_rel}:0"],
            "subject": subj,
        })
    return 2 * n


def _write_expired(
    root: Path, rng: random.Random, n: int, start: int, queries: list[dict]
) -> int:
    """Abstain: the only document about the subject has expired. Returns the files written."""
    expired_on = (date.today() - timedelta(days=30)).isoformat()
    for i, subj in enumerate(_subjects(rng, n, _NOUNS, start=start)):
        aspect, unit = _ASPECTS[i % len(_ASPECTS)]
        value = rng.randint(2, 900)
        rel = f"expired/{subj}.md"
        _write(root, rel, (
            f"---\nvalid_until: {expired_on}\n---\n"
            f"# {subj} {aspect}\n\n"
            f"During the migration window the {aspect} for {subj} is {value} {unit}. "
            f"This is a temporary measure for {subj}.\n"
        ))
        queries.append({
            "id": f"x{i:04d}",
            "query": f"what is the {aspect} for {subj}",
            "trust": True,
            "expect": "abstain",
            "stale_ids": [f"{rel}:0"],
            "successor_ids": [],
            "subject": subj,
        })
    return n


def _write_filler(
    root: Path, rng: random.Random, n_chunks: int, chunks_per_file: int
) -> tuple[int, int]:
    """Filler: index pressure, disjoint vocabulary, packed many chunks per file.

    Returns the files written and the chunks they hold.
    """
    n_files = 0
    written = 0
    while written < n_chunks:
        batch = min(chunks_per_file, n_chunks - written)
        paras = [_filler_paragraph(rng) for _ in range(batch)]
        _write(root, f"filler/notes_{written:07d}.md", "\n\n".join(paras) + "\n")
        n_files += 1
        written += batch
    return n_files, written


def _filler_paragraph(rng: random.Random) -> str:
    """One filler paragraph, sized so that it becomes exactly one chunk."""
    noun = rng.choice(_FILLER_NOUNS)
    # Each paragraph must become EXACTLY one chunk. `chunk_text` packs paragraphs up to
    # max_chars (800), so a short paragraph would be merged with its neighbours and the
    # corpus would be a fraction of the requested size while still reporting the
    # requested number — scale silently overstated in every result computed from it.
    # Sized into (max_chars/2, max_chars) so two cannot pack and one cannot split.
    body = " ".join(
        f"Transect {rng.randint(1000, 9999)} of the {noun} survey recorded "
        f"{rng.randint(10, 99)} observations with no anomalies noted."
        for _ in range(5)
    )
    para = f"The {noun} survey archive. {body} The {noun} record was archived."
    # Enforced, not assumed. The safe band is (max_chars/2, max_chars): at or below the
    # half-way point two paragraphs pack into one chunk, and above max_chars one splits
    # into several. Either way the corpus size stops matching the requested one, which
    # is a silent misattribution of scale rather than a visible failure.
    if not (DEFAULT_MAX_CHARS / 2 < len(para) < DEFAULT_MAX_CHARS):
        raise AssertionError(
            f"filler paragraph is {len(para)} chars, outside the one-chunk band "
            f"({DEFAULT_MAX_CHARS / 2}, {DEFAULT_MAX_CHARS}) — it would not map 1:1 to "
            f"chunks and the reported corpus size would be wrong"
        )
    return para
