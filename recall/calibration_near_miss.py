"""Near-miss coverage: what a calibration's certificate does and does not vouch for. Report only.

`recall.wizard.queryset.generate_offline` builds the unanswerable class from subjects the corpus
never touches, on purpose (`recall/eval/synthetic.py`, 70-76): a gap class sharing the corpus's
vocabulary is not separable by score, and fitting a threshold to it fits noise. The price is that
the certificate says nothing about questions that ARE in the corpus's vocabulary and still have no
answer in it, and those are the questions an agent actually asks. Measured 2026-10-08: on one
corpus the offline probes certified at 0.960 while realistic near-misses separated at 0.699; on
another, 20 of 20 questions about invented subjects got a trusted hit about something else.

This module measures that gap at calibration time without changing the fit. The two probe classes
have different sources:

* **unknown entity**: starts from an answerable query drawn from calibration labels, then asks about
  a synthetic code the corpus never contains ("... in QK4817?"). The unknown-term gate
  (`recall.unknown_terms`) exists to reject these.
* **in-vocabulary**: one chunk's heading (or, without a usable heading, its two most distinctive
  terms) joined to another chunk's distinctive term, kept only when no single chunk contains every
  content word. Every word is the corpus's own; no chunk
  is the source. Score alone rarely rejects these, and nothing else in RE-call does yet.

Each probe counts as rejected when the trust gate would not give it an `ok` hit: its best cosine is
below the threshold, or the unknown-term gate names one of its terms. The rates are stored with the
calibration and printed with its status. A certificate whose in-vocabulary rejection is below
`PROVISIONAL_BAR`, or for which fewer than `MIN_PROBES` such probes could be built (reported as
unmeasured), is reported as provisional for in-vocabulary near-misses. The certified/
uncertified decision is untouched: coverage is a report, not a gate, and a store that cannot run
the unknown-term gate (one with no vocabulary lookup) must not lose a certification it holds
because of a measurement it cannot act on.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from recall.embedding_core import Embedder, embed_queries
from recall.hidden_sources import including_hidden
from recall.observability import get_logger
from recall.security_policy import source_policy_configured
from recall.term_presence import check_unknown_terms, gate_enabled
from recall.support import (
    CLASSES as CLASSES,
    MIN_PROBES as MIN_PROBES,
    PROVISIONAL_BAR as PROVISIONAL_BAR,
)
from recall.query_text import (
    ANSWERABLE_TEMPLATES,
    STOPWORDS,
    distinctive_terms,
    document_frequency,
    heading_of,
    word_tokens,
)

#: What status says when a calibration has no readable coverage report, lite and PostgreSQL alike.
UNAVAILABLE_MESSAGE = "near-miss coverage unavailable; provisional for in-vocabulary near-misses"

_log = get_logger("near_miss")


def coverage_summary(
    read: Callable[[str], dict[str, Any] | None], calibration_id: str
) -> tuple[dict[str, Any] | None, str]:
    """A calibration's stored coverage and its status line. Fail-open, for every surface.

    Lite status, PostgreSQL status and the calibrate CLI all report coverage the same way: the
    report and `describe` of it, or `UNAVAILABLE_MESSAGE` when there is none or it cannot be read.
    An optional report never fails the surface that prints it; a reader error logs its type only,
    because a provider or driver message may carry private input.
    """
    # `describe` is inside the catch: Lite's reader returns the stored row unvalidated, so a damaged
    # row must read as unavailable here rather than fail the status call that prints it.
    try:
        report = read(calibration_id)
        if not report:
            return None, UNAVAILABLE_MESSAGE
        return report, describe(report) + _serving_gate_note(report)
    except Exception as exc:  # BROAD-CATCH: fail-open, an optional report never fails its caller
        _log.warning("Optional near-miss coverage unavailable (%s)", type(exc).__name__)
        return None, UNAVAILABLE_MESSAGE


def _serving_gate_note(report: dict[str, Any]) -> str:
    """Say so when this process would not run the unknown-term gate the fit measured with.

    A PostgreSQL fit usually runs in a CLI, wizard or desktop process, not in the server that
    prints its status, so the stored `checked` can describe a gate this process has switched off
    (`RECALL_UNKNOWN_TERM_GATE`) or cannot consult (a source policy scopes every request, and a
    scoped request reports the check unavailable).
    """
    if report.get("unknown_term_gate") != "checked":
        return ""
    if not gate_enabled():
        state = "disabled"
    elif source_policy_configured():
        state = "unavailable"
    else:
        return ""
    return f"; unknown-term gate {state} in this process (coverage was measured with it checked)"


def _invented_codes(corpus_words: set[str], rng: random.Random, count: int) -> list[str]:
    """Codes like QK4817 that occur nowhere in the corpus, deterministic for the seed."""
    letters = "BCDFGHJKLMNPQRSTVWXZ"
    codes: list[str] = []
    while len(codes) < count:
        code = rng.choice(letters) + rng.choice(letters) + f"{rng.randrange(1000, 10000)}"
        if code.lower() not in corpus_words and code not in codes:
            codes.append(code)
    return codes


def _base_words(chunk: str, df: Any, total: int) -> str:
    """What an in-vocabulary probe is about: the chunk's heading, or its two most distinctive terms.

    The heading alone is not enough. Measured 2026-10-09: four documents without markdown headings
    gave zero probes, so the corpus that most needed the warning got none; and a heading with one
    prose word ("AR25: lesson 1" yields only "lesson") gave probes that all read alike.
    """
    heading = heading_of(chunk)
    if len(heading.split()) >= 2:
        return heading
    terms = distinctive_terms(chunk, df, total, 2)
    return " ".join(terms) if len(terms) == 2 else ""


def near_miss_probes(
    chunks: Sequence[str], answerable_queries: Sequence[str], *, per_class: int, seed: int = 0
) -> dict[str, list[str]]:
    """Up to `per_class` probes of each class, built from the corpus and its answerable probes."""
    rng = random.Random(seed)
    corpus_words = set(word_tokens(chunks))
    base = list(answerable_queries)[:per_class]
    codes = _invented_codes(corpus_words, rng, len(base))
    unknown = [f"{q.rstrip(' ?')} in {code}?" for q, code in zip(base, codes, strict=True)]

    df = document_frequency(chunks)
    total = len(chunks)
    chunk_words = [set(word_tokens([c])) for c in chunks]
    word_chunks: dict[str, set[int]] = {}
    for index, words in enumerate(chunk_words):
        for word in words:
            word_chunks.setdefault(word, set()).add(index)
    order = rng.sample(range(total), total)
    in_vocab: list[str] = []
    seen: set[str] = set()
    for i in order:
        if len(in_vocab) >= per_class:
            break
        about = _base_words(chunks[i], df, total)
        if not about:
            continue
        j = rng.randrange(total)
        if j == i:
            continue
        own = set(about.split())
        term = next((t for t in distinctive_terms(chunks[j], df, total, 3)
                     if t not in own and t not in chunk_words[i]), None)
        if term is None:
            continue
        subject = f"{about} {term}"
        content = {w for w in word_tokens([subject]) if w not in STOPWORDS}
        if subject in seen or _has_joint_chunk(content, word_chunks, total):
            continue
        seen.add(subject)
        template = ANSWERABLE_TEMPLATES[len(in_vocab) % len(ANSWERABLE_TEMPLATES)]
        in_vocab.append(template.format(terms=subject))
    return {"unknown_entity": unknown, "in_vocabulary": in_vocab}


def _has_joint_chunk(content: set[str], word_chunks: dict[str, set[int]], total: int) -> bool:
    """Whether one chunk contains every content word, without scanning all chunks."""
    if not content:
        return total > 0
    postings = [word_chunks.get(word, set()) for word in content]
    postings.sort(key=len)
    return bool(postings[0].intersection(*postings[1:]))


def near_miss_coverage(
    store: Any, embedder: Embedder, threshold: float, probes: dict[str, list[str]]
) -> dict[str, Any]:
    """How many probes of each class the trust gate rejects at `threshold`."""
    report: dict[str, Any] = {}
    gate = "unavailable"
    refused: dict[str, int] = {}
    scored: list[tuple[str, str]] = []
    for name in CLASSES:
        refused[name] = 0
        for query in probes.get(name, []):
            check = check_unknown_terms(store, query)
            gate = check.status
            # A probe the vocabulary check refuses is rejected whatever its score, so it needs
            # neither an embedding nor an exact scan.
            if check.unknown:
                refused[name] += 1
            else:
                scored.append((name, query))
    # Every probe the check let through, embedded in one call where the embedder batches.
    vectors = embed_queries(embedder, [query for _name, query in scored]) if scored else []
    below = dict.fromkeys(CLASSES, 0)
    for (name, _query), vector in zip(scored, vectors):
        below[name] += float(store.top_cosine(vector)) < threshold
    for name in CLASSES:
        queries = probes.get(name, [])
        rejected = refused[name] + below[name]
        n = len(queries)
        report[name] = {
            "n": n, "rejected": rejected, "rate": round(rejected / n, 3) if n else None,
            "state": "measured" if n >= MIN_PROBES else "unmeasured",
        }
    report["unknown_term_gate"] = gate
    in_vocab = report["in_vocabulary"]
    # Unmeasured counts as provisional: a class nobody could test is not a class the certificate
    # covers, and saying nothing about it is how a 0.979 certificate went unwarned.
    report["provisional_in_vocabulary"] = in_vocab["state"] == "unmeasured" or (
        in_vocab["n"] > 0 and in_vocab["rejected"] / in_vocab["n"] < PROVISIONAL_BAR
    )
    return report


@including_hidden()
def fit_coverage(
    store: Any,
    embedder: Embedder,
    threshold: float,
    texts: Sequence[str],
    labels: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The coverage report a fit measures: probes from its chunks and answerable questions.

    The one rule both stores' fits use (`recall.lite.calibration.auto_calibrate` and
    `CalibrationRepository._record_near_miss_coverage`), so the parity the two promise is code,
    not two copies kept in step.
    """
    asked = [str(item["query"]) for item in labels if item.get("answerable") is True]
    probes = near_miss_probes(list(texts), asked, per_class=len(asked))
    return near_miss_coverage(store, embedder, threshold, probes)


def describe(report: dict[str, Any]) -> str:
    """One line for a status message."""
    parts = []
    for name in CLASSES:
        entry = report.get(name, {})
        label = name.replace("_", "-")
        if entry.get("state") == "unmeasured":
            parts.append(f"{label} unmeasured ({entry.get('n', 0)} probe(s) could be built)")
        else:
            parts.append(f"{label} {entry['rejected']}/{entry['n']} rejected")
    line = "near-miss coverage: " + ", ".join(parts)
    if report.get("provisional_in_vocabulary"):
        line += "; provisional for in-vocabulary near-misses"
    if report.get("unknown_term_gate") != "checked":
        line += f"; unknown-term gate {report.get('unknown_term_gate')}"
    return line
