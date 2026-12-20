"""Generation identity from a store snapshot or legacy handle."""
from __future__ import annotations


def store_generation_id(store: object) -> str:
    """The generation a store reads: its binding's ``generation_id``, else its ``generation_id``
    attribute, else ``"legacy"``; an empty or None value counts as absent."""
    reader = getattr(store, "generation_binding", None)
    if callable(reader):
        generation = reader().get("generation_id")
        if generation:
            return str(generation)
    return str(getattr(store, "generation_id", None) or "legacy")
