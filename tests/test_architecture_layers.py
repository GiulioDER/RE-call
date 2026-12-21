"""Regression proofs for the numbered architecture layer policy."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("architecture_layer_check", _ROOT / "tools" / "architecture_map.py")
assert _SPEC is not None and _SPEC.loader is not None
architecture_map = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = architecture_map
_SPEC.loader.exec_module(architecture_map)
_POLICY = _ROOT / "docs" / "architecture_layers.toml"


@pytest.mark.parametrize(
    ("source", "source_rank", "target", "target_rank"),
    [
        pytest.param("recall.document", 0, "recall.extraction", 2, id="numbered"),
        pytest.param("recall", -1, "recall.calibration_v2", 3, id="facade"),
        pytest.param("recall.lite.writer_lock", 0, "recall.extraction", 2, id="lite-importer"),
        pytest.param("recall.document", 0, "recall.lite.receipts", 1, id="lite-target"),
    ],
)
def test_a_new_upward_import_is_rejected(
    source: str, source_rank: int, target: str, target_rank: int,
) -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-upward-imports."""
    policy = architecture_map.load_layer_policy(_POLICY)

    assert architecture_map.layer_problems({source, target}, [(source, target)], policy) == [
        f"Upward import: {source} (L{source_rank}) -> {target} (L{target_rank})"
    ]
    assert architecture_map.layer_problems({source, target}, [(target, source)], policy) == []


def test_lazy_calibration_status_import_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Cites red_proofs.toml#architecture-layers-resolve-lazy-facade-imports."""
    package = tmp_path / "recall"
    package.mkdir()
    (package / "__init__.py").write_bytes((_ROOT / "recall" / "__init__.py").read_bytes())
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / _POLICY.name).write_bytes(_POLICY.read_bytes())
    output = docs / "map.md"
    output.write_text("unchanged", encoding="utf-8")
    source = "recall.atomic_write"
    importer = package / "atomic_write.py"
    runtime = SimpleNamespace(
        modules={source, "recall", "recall.calibration_v2"},
        find_modules_directly_imported_by=lambda module: {"recall"} if module == source else set(),
        find_modules_that_directly_import=lambda module: {source} if module == "recall" else set(),
        get_import_details=lambda **_: [{"line_number": 1}],
    )
    monkeypatch.setattr(architecture_map, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(architecture_map, "_build_graph", lambda *_, **__: runtime)
    monkeypatch.setattr(architecture_map, "build_map", lambda: "unchanged")
    monkeypatch.setattr(sys, "argv", ["architecture_map.py", "--check", "--output", str(output)])

    for statement in (
        "from recall import CalibrationStatus",
        "from recall import (\n    CalibrationStatus as Status,\n    __version__,\n)",
        "from . import CalibrationStatus",
        "from recall import *",
    ):
        importer.write_text(statement + "\n", encoding="utf-8")
        status = architecture_map.main()
        messages = capsys.readouterr().out.splitlines()
        assert status == 1, (statement, messages)
        assert "Upward import: recall.atomic_write (L0) -> recall.calibration_v2 (L3)" in messages

    importer.write_text(
        "from recall import __version__\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from recall import CalibrationStatus\n",
        encoding="utf-8",
    )
    assert architecture_map.main() == 0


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


def test_new_modules_need_a_layer() -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-unclassified-modules."""
    policy = architecture_map.load_layer_policy(_POLICY)
    modules = {"recall.application.new_workflow", "recall.lite.new_table"}
    assert architecture_map.layer_problems(modules, [], policy) == [
        "recall.application.new_workflow has no architecture layer;"
        " fix: classify it in docs/architecture_layers.toml",
        "recall.lite.new_table has no architecture layer;"
        " fix: classify it in docs/architecture_layers.toml",
    ]


def test_ci_refuses_function_local_import_cycles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Cites red_proofs.toml#architecture-refuses-runtime-import-cycles."""
    pytest.importorskip("grimp")
    package = tmp_path / "recall"
    package.mkdir()
    (package / "__init__.py").write_bytes((_ROOT / "recall" / "__init__.py").read_bytes())
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / _POLICY.name).write_bytes(_POLICY.read_bytes())
    output = docs / "map.md"
    output.write_text("unchanged", encoding="utf-8")
    (package / "atomic_write.py").write_text("import recall.errors\n", encoding="utf-8")
    errors = package / "errors.py"
    errors.write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import recall.atomic_write\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "recall", raising=False)
    monkeypatch.setattr(architecture_map, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(architecture_map, "ROOT_PACKAGES", ("recall",))
    monkeypatch.setattr(architecture_map, "build_map", lambda: "unchanged")
    monkeypatch.setattr(sys, "argv", ["architecture_map.py", "--check", "--output", str(output)])

    assert architecture_map.main() == 0
    capsys.readouterr()
    errors.write_text("def load():\n    import recall.atomic_write\n", encoding="utf-8")

    assert architecture_map.main() == 1
    assert "Runtime import cycle: recall.errors -> recall.atomic_write -> recall.errors" in capsys.readouterr().out
