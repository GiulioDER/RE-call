"""Query labels, exact cosine sampling and held-out rates for calibration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from recall.calibration import best_threshold
from recall.calibration_rates import fraction_true
from recall.embeddings import Embedder, embed_query
from recall.hidden_sources import including_hidden

if TYPE_CHECKING:
    from recall.store import PgVectorStore


CALIBRATION_DENSE_K = 200


@including_hidden()
def measure_top_cosines(
    store: PgVectorStore, embedder: Embedder, queries: list[dict]
) -> tuple[list[float], list[float]]:
    """Best dense cosine per labeled query -> (answerable, unanswerable) sample lists.

    Single source of the sampling rule for both `calibrate()` and the trust evaluation —
    validity-sensitive (`trust`) queries carry no answerable label and are skipped.

    "Best" means the exact maximum over the scope, not the top hit of an approximate search. See
    the comment in the loop, and `PgVectorStore.top_cosine` for the measurement that guarantees it.
    """
    ans: list[float] = []
    unans: list[float] = []
    for q in queries:
        if q.get("trust"):
            continue
        # `top_cosine`, not `query_dense(k=1)`. Both mean "the best cosine in scope", but only one
        # of them computes it: `ORDER BY ... LIMIT 1` may be served from the HNSW index, whose walk
        # is filter-blind, so a tenant- or generation-scoped query can return a merely-reachable
        # row instead of the nearest one. Measured 2026-08-22 on a 60,000-chunk generation:
        # `query_dense(k=1)` reported 0.000000 against a true maximum of 0.707107, with the planner
        # choosing the index unprompted. Every number this function returns is EVIDENCE — it fits
        # the abstention threshold, and `CalibrationRepository.carry_forward` re-scores a parent's
        # query set against a child generation to decide whether that threshold still separates.
        # Under-measuring the unanswerable class lowers `false_confirm_rate`, which is precisely
        # the direction that makes a broken threshold certify.
        vector = embed_query(embedder, q["query"])
        top_cosine = getattr(store, "top_cosine", None)
        if callable(top_cosine):
            top = top_cosine(vector)
        else:
            hits = store.query_dense(vector, k=CALIBRATION_DENSE_K)
            # The two branches treat "nothing" differently on purpose. `top_cosine` returns 0.0
            # only when an EXACT aggregate saw no rows, which proves the scope is empty. An empty
            # result here comes from an approximate, filter-blind index walk and proves nothing,
            # and recording it as 0.0 would count an unanswerable query as a correct abstention.
            if not hits:
                raise RuntimeError("empty result is not a calibration data point")
            top = max(float(hit.score) for hit in hits)
        (ans if q["answerable"] else unans).append(top)
    return ans, unans


def loo_threshold_rates(
    answerable: list[float], unanswerable: list[float]
) -> tuple[float, float]:
    """Leave-one-out cross-validated ``(fcr, false_abstain)`` for the fitted gap threshold.

    `best_threshold` is an optimiser: it minimises misclassification on the samples handed to
    it. Scoring it on those same samples therefore measures the optimiser's objective, not the
    threshold's ability to generalise — on separable data the answer is 0.00 before any data is
    collected. This refits the threshold once per sample, holding that sample out, and scores
    only the held-out one:

    - **fcr** — for each unanswerable sample, refit on everything else and count it as a
      failure when the guard does NOT fire on it (``cos >= thr``, i.e. wrongly confident).
    - **false_abstain** — the mirror on the answerable side: refit without it and count a
      failure when it falls below the threshold (a real answer wrongly abstained on).

    A class with fewer than two samples cannot be cross-validated (the fold would fit on an
    empty class), so its rate is NaN rather than a fabricated score — the same convention
    `fraction_true` uses. The two classes are reported independently: a corpus can support LOO
    on one side and not the other.
    """
    fcr_flags = [
        u >= best_threshold(answerable, unanswerable[:i] + unanswerable[i + 1:])
        for i, u in enumerate(unanswerable)
    ] if len(unanswerable) >= 2 else []
    abstain_flags = [
        a < best_threshold(answerable[:i] + answerable[i + 1:], unanswerable)
        for i, a in enumerate(answerable)
    ] if len(answerable) >= 2 else []
    return fraction_true(fcr_flags), fraction_true(abstain_flags)


def load_query_sets(path: Path) -> tuple[list[dict], list[dict]]:
    """Read labeled and trust-only queries from the same file snapshot."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("queries file must contain a JSON array of objects")
    labeled = [entry for entry in entries if not entry.get("trust")]
    if any(
        not isinstance(entry.get("query"), str)
        or not entry["query"].strip()
        or not isinstance(entry.get("answerable"), bool)
        for entry in labeled
    ):
        raise ValueError("queries file entries need nonblank 'query' text and boolean 'answerable' labels")
    return labeled, [entry for entry in entries if entry.get("trust")]


def load_labeled_queries(path: Path) -> list[dict]:
    """Load the validated queries used to fit the threshold."""
    return load_query_sets(path)[0]
