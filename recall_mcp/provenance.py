"""Compatibility imports for shared fact provenance."""

from recall.application.provenance import (
    FACT_WRITE_DSN_ENV as FACT_WRITE_DSN_ENV,
    _applied_generation as _applied_generation,
    _fact_backend_dsns as _fact_backend_dsns,
    _fact_backends as _fact_backends,
    _fact_write_dsn as _fact_write_dsn,
    _keyed as _keyed,
    _measured as _measured,
    _read_generation as _read_generation,
    _readable_whole as _readable_whole,
    _require_access_context as _require_access_context,
    _revalidated_card as _revalidated_card,
    apply_fact_memory as apply_fact_memory,
    current_facts_memory as current_facts_memory,
    observe_fact_memory as observe_fact_memory,
    register_evidence_cards as register_evidence_cards,
)
