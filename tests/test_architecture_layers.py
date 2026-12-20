"""Regression proofs for the numbered architecture layer policy."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("architecture_layer_check", _ROOT / "tools" / "architecture_map.py")
assert _SPEC is not None and _SPEC.loader is not None
architecture_map = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = architecture_map
_SPEC.loader.exec_module(architecture_map)
_POLICY = _ROOT / "docs" / "architecture_layers.toml"


def test_a_new_upward_import_is_rejected() -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-upward-imports."""
    policy = architecture_map.load_layer_policy(_POLICY)
    source, target = "recall.document", "recall.extraction"

    assert architecture_map.layer_problems({source, target}, [(source, target)], policy) == [
        "Upward import: recall.document (L0) -> recall.extraction (L2)"
    ]
    assert architecture_map.layer_problems({source, target}, [(target, source)], policy) == []


def test_all_reviewed_imports_stay_forbidden_after_layer_changes() -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-reviewed-imports."""
    original = architecture_map.load_layer_policy(_POLICY)
    modules = {module for pair in original.reviewed_imports for module in pair}
    policy = replace(original, ranks=dict.fromkeys(modules, 0.0))

    assert len(policy.reviewed_imports) == 74
    assert architecture_map.layer_problems(modules, policy.reviewed_imports, policy) == [
        f"Reviewed upward import restored: {source} -> {target}"
        for source, target in sorted(policy.reviewed_imports)
    ]


def test_new_modules_need_a_layer_outside_lite() -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-unclassified-modules."""
    policy = architecture_map.load_layer_policy(_POLICY)

    assert architecture_map.layer_problems({"recall.application.new_workflow", "recall.lite.new_table"}, [], policy) == [
        "recall.application.new_workflow has no architecture layer;"
        " fix: classify it in docs/architecture_layers.toml"
    ]
