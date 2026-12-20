"""Regression proofs for the numbered architecture layer policy."""

from dataclasses import replace

from tools.architecture_map import REPOSITORY_ROOT, layer_problems, load_layer_policy


def test_a_new_upward_import_is_rejected() -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-upward-imports."""
    policy = load_layer_policy(REPOSITORY_ROOT / "docs" / "architecture_layers.toml")
    source, target = "recall.document", "recall.extraction"

    assert layer_problems({source, target}, [(source, target)], policy) == [
        "Upward import: recall.document (L0) -> recall.extraction (L2)"
    ]
    assert layer_problems({source, target}, [(target, source)], policy) == []


def test_all_reviewed_imports_stay_forbidden_after_layer_changes() -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-reviewed-imports."""
    original = load_layer_policy(REPOSITORY_ROOT / "docs" / "architecture_layers.toml")
    modules = {module for pair in original.reviewed_imports for module in pair}
    policy = replace(original, ranks=dict.fromkeys(modules, 0.0))

    assert len(policy.reviewed_imports) == 74
    assert layer_problems(modules, policy.reviewed_imports, policy) == [
        f"Reviewed upward import restored: {source} -> {target}"
        for source, target in sorted(policy.reviewed_imports)
    ]


def test_new_modules_need_a_layer_outside_lite() -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-unclassified-modules."""
    policy = load_layer_policy(REPOSITORY_ROOT / "docs" / "architecture_layers.toml")

    assert layer_problems({"recall.application.new_workflow", "recall.lite.new_table"}, [], policy) == [
        "recall.application.new_workflow has no architecture layer;"
        " fix: classify it in docs/architecture_layers.toml"
    ]
