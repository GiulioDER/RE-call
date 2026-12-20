"""Build a calibration report from a corpus directory and labeled queries."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from recall.calibration import best_threshold
from recall.calibration_rates import false_confident_rate
from recall.calibration_sampling import load_labeled_queries, loo_threshold_rates, measure_top_cosines
from recall.context import context_policy_for_profile
from recall.embeddings import Embedder, embedding_profile_id
from recall.index import Indexer
from recall.store import PgVectorStore


EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


@dataclass
class CalibrationReport:
    """Measurement REPORT (raw samples + FCRs) — distinct from the runtime artifact
    `recall.calibration.Calibration` (embedder/threshold/scale)."""

    embedder: str
    answerable_max_cos: list[float]
    unanswerable_max_cos: list[float]
    suggested_threshold: float
    fcr_at_050: float
    #: IN-SAMPLE false-confident rate at `suggested_threshold`. `best_threshold` minimises
    #: misclassification on exactly these samples, so on separable data this is 0.00 by
    #: arithmetic, not by measurement. Kept as a diagnostic; `fcr_heldout` is the publishable
    #: number.
    fcr_at_suggested: float
    #: Leave-one-out cross-validated rates — the honest, out-of-sample read (NaN when a class
    #: has fewer than two samples, i.e. when a fold would fit on nothing).
    fcr_heldout: float = float("nan")
    false_abstain_heldout: float = float("nan")


def calibrate(
    dsn: str, embedder: Embedder, corpus_dir: Path | None = None, queries_path: Path | None = None,
    *, labeled_queries: list[dict] | None = None,
) -> CalibrationReport:
    """Measure the best dense cosine per query (answerable vs unanswerable) and suggest a gap
    threshold that separates them. `CalibrationReport.answerable_max_cos`/`unanswerable_max_cos` are the
    raw per-query top-cosine samples; `fcr_at_050`/`fcr_at_suggested` are the false-confident rates
    at the default 0.50 vs the suggested threshold. Pass `labeled_queries` to reuse an already
    validated snapshot instead of reading `queries_path`.
    """
    corpus_dir = corpus_dir or (EVAL_DIR / "corpus")
    if queries_path is not None and labeled_queries is not None:
        raise ValueError("provide either queries_path or labeled_queries")
    queries = (
        labeled_queries
        if labeled_queries is not None
        else load_labeled_queries(Path(queries_path or (EVAL_DIR / "queries.json")))
    )
    table = "cal_" + uuid.uuid4().hex[:8]
    store = PgVectorStore(dsn, dim=embedder.dim, table=table)
    try:
        store.ensure_schema()
        Indexer(
            store,
            embedder,
            context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
        ).index_path(corpus_dir)
        ans, unans = measure_top_cosines(store, embedder, queries)
    finally:
        try:
            store.drop_table()
        except Exception:  # BROAD-CATCH: fail-open
            pass  # best-effort drop of the throwaway uuid table
        finally:
            store.close()

    thr = best_threshold(ans, unans)
    # gap_warning fires when the best cosine is below the threshold; on an unanswerable query a
    # working guard fires (gap=True). false_confident_rate counts the ones where it did NOT fire.
    #
    # fcr_050 is a genuine measurement: 0.50 is a fixed constant, chosen before seeing these
    # samples. fcr_sug is NOT — `thr` was fitted to `unans`, so it is reported as an in-sample
    # diagnostic and the cross-validated `fcr_heldout` is the number to publish.
    fcr_050 = false_confident_rate([mc < 0.50 for mc in unans])
    fcr_sug = false_confident_rate([mc < thr for mc in unans])
    fcr_heldout, false_abstain_heldout = loo_threshold_rates(ans, unans)
    return CalibrationReport(
        embedding_profile_id(embedder), ans, unans, thr, fcr_050, fcr_sug,
        fcr_heldout, false_abstain_heldout
    )
