"""Regression proofs for the numbered architecture layer policy."""

import importlib.util
import subprocess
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
    ("source", "source_layer", "target", "target_layer"),
    [
        pytest.param(
            "recall.document", "0 Primitives", "recall.extraction", "2 Ingestion and embedding", id="numbered",
        ),
        pytest.param(
            "recall", "-1 Facade", "recall.calibration_v2", "3 Generations and calibration", id="facade",
        ),
        pytest.param(
            "recall.lite.writer_lock", "0 Primitives",
            "recall.extraction", "2 Ingestion and embedding", id="lite-importer",
        ),
        pytest.param(
            "recall.document", "0 Primitives",
            "recall.lite.receipts", "1 Storage and operations", id="lite-target",
        ),
    ],
)
def test_a_new_upward_import_is_rejected(
    source: str, source_layer: str, target: str, target_layer: str,
) -> None:
    """Cites red_proofs.toml#architecture-layers-refuse-upward-imports."""
    policy = architecture_map.load_layer_policy(_POLICY)

    assert architecture_map.layer_problems({source, target}, [(source, target)], policy) == [
        f"Upward import: {source} ({source_layer}) imports {target} ({target_layer})"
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
        assert (
            "Upward import: recall.atomic_write (0 Primitives)"
            " imports recall.calibration_v2 (3 Generations and calibration)"
        ) in messages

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
    assert architecture_map.layer_problems(modules, [], policy)[:2] == [
        "recall.application.new_workflow has no architecture layer;"
        " fix: classify it in docs/architecture_layers.toml",
        "recall.lite.new_table has no architecture layer;"
        " fix: classify it in docs/architecture_layers.toml",
    ]


def test_an_unassigned_module_is_told_how_to_choose_a_rank() -> None:
    """Cites red_proofs.toml#architecture-layers-explain-how-to-choose-a-rank."""
    policy = architecture_map.load_layer_policy(_POLICY)
    guide = architecture_map.layer_problems({"recall.new"}, [], policy)[1:]

    assert len(guide) == 1 + len(set(policy.ranks.values()))
    assert guide[0].startswith("To choose a rank:")
    assert guide[1] == "  -1 Facade"
    assert "  3.75 Compiled graph search step" in guide
    assert architecture_map.layer_problems({"recall.document"}, [], policy) == []


_NAMED = '[layer_names."0"]\nname = "Low"\ndescription = "Primitives."\n'


@pytest.mark.parametrize(
    ("names", "message"),
    [
        pytest.param("", "Architecture layers in use without a name: 0;", id="no-table"),
        pytest.param(
            _NAMED + '[layer_names."1.5"]\nname = "Empty"\ndescription = "Nothing."\n',
            "Named architecture layers that hold no module: 1.5;", id="unused",
        ),
        pytest.param(
            _NAMED.replace("Low", " "), "Architecture layer 0 has no name;", id="blank-name",
        ),
        pytest.param(
            _NAMED.replace('description = "Primitives."\n', ""),
            "Architecture layer 0 has no description;", id="no-description",
        ),
    ],
)
def test_every_rank_in_use_and_no_other_is_named(tmp_path: Path, names: str, message: str) -> None:
    """Cites red_proofs.toml#architecture-layers-need-a-name-for-each-rank,
    red_proofs.toml#architecture-layers-refuse-a-name-for-an-unused-rank and
    red_proofs.toml#architecture-layers-refuse-a-blank-name-or-description."""
    path = tmp_path / "layers.toml"
    layers = '[layers]\n"0" = ["recall.low"]\n"1.5" = []\n'
    path.write_text(f"reviewed_imports = []\n{_NAMED}{layers}", encoding="utf-8")
    assert architecture_map.load_layer_policy(path).names == {0.0: "Low"}

    path.write_text(f"reviewed_imports = []\n{names}{layers}", encoding="utf-8")
    try:
        architecture_map.load_layer_policy(path)
    except ValueError as error:
        refusal = str(error)
    else:
        refusal = "accepted"
    assert refusal.startswith(message)


def test_compare_reports_missing_grimp() -> None:
    """Cites red_proofs.toml#architecture-compare-needs-grimp."""
    result = subprocess.run(
        [sys.executable, "-E", "-S", "tools/architecture_map.py", "--compare", "HEAD", "HEAD"],
        cwd=_ROOT,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )

    expected = 'Architecture comparison requires Grimp. Run python -m pip install -e ".[analysis]"'
    has_only_install_hint = result.stderr.splitlines() == [expected]
    assert result.returncode != 0
    assert result.stdout == ""
    assert has_only_install_hint, "Compare must print exactly one Grimp installation hint"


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
