"""Compatibility imports for shared fact provenance."""

from recall.application.provenance import (
    FACT_WRITE_DSN_ENV as FACT_WRITE_DSN_ENV,
    apply_fact_memory as apply_fact_memory,
    current_facts_memory as current_facts_memory,
    observe_fact_memory as observe_fact_memory,
    register_evidence_cards as register_evidence_cards,
)
