from __future__ import annotations

import importlib.util
from pathlib import Path
import tomllib

import pytest
import yaml


@pytest.fixture(scope="module")
def checker():
    path = Path(__file__).parents[1] / "scripts" / "check_optional_imports.py"
    spec = importlib.util.spec_from_file_location("check_optional_imports", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_required_profiles_have_independent_contracts(checker) -> None:
    declared = set(
        tomllib.loads(
            (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]["optional-dependencies"]
    )
    assert declared | {"core"} == set(checker.PROFILE_IMPORTS)
    assert len(checker.PROFILE_IMPORTS) == len(set(checker.PROFILE_IMPORTS))


def test_ci_installs_every_profile_on_its_own(checker) -> None:
    """Every import profile has one CI matrix row that installs exactly its own extra."""
    workflow = yaml.safe_load(
        (Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    rows = workflow["jobs"]["optional-import-profiles"]["strategy"]["matrix"]["include"]
    profiles = [row["profile"] for row in rows]
    assert sorted(profiles) == sorted(checker.PROFILE_IMPORTS)
    for row in rows:
        assert row["extra"] == ("" if row["profile"] == "core" else f"[{row['profile']}]"), row


def test_core_profile_imports_in_the_current_environment(checker) -> None:
    assert checker.verify_profile("core") == []


def test_llamaindex_profile_checks_the_guarded_external_host(checker) -> None:
    failures = checker.verify_profile("llamaindex")
    if failures:
        assert all("llama-index-core" in failure for failure in failures), failures


def test_agent_profile_checks_its_default_pool_dependency(checker, monkeypatch) -> None:
    """DEPLOY-001: a minimal agent install must detect the default pool dependency.

    Red proof: the pre-fix checker reports no failures when psycopg_pool alone
    is missing, so the final assertion fails. Other optional imports are inert
    fixtures; this checks the missing-dependency signal rather than the SDK.
    """
    from types import SimpleNamespace

    def import_module(name):
        if name == "psycopg_pool":
            raise ModuleNotFoundError("No module named 'psycopg_pool'")
        return SimpleNamespace(_import_sdk=lambda: None)

    monkeypatch.setattr(checker.importlib, "import_module", import_module)
    failures = checker.verify_profile("agent")
    assert any("psycopg_pool" in failure for failure in failures), failures
