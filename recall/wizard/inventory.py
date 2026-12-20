"""Compatibility imports for corpus inventories."""

from recall.corpus_inventory import (
    DEFAULT_GLOB as DEFAULT_GLOB,
    FALLBACK_MEDIA_TYPE as FALLBACK_MEDIA_TYPE,
    MEDIA_TYPES as MEDIA_TYPES,
    InventoryReport as InventoryReport,
    _READ_CHUNK_BYTES as _READ_CHUNK_BYTES,
    _is_non_relative_pattern as _is_non_relative_pattern,
    build_inventory as build_inventory,
    build_inventory_report as build_inventory_report,
    media_type_for as media_type_for,
    write_inventory as write_inventory,
)
