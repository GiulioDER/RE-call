"""Each setting below has one parser, and MCP startup validation and every reader use it.

A reader that parsed one of these variables itself could read a value differently from startup:
accept what startup refuses (a library caller never passes startup), refuse what startup admits
(the server then fails per request), or refuse it with different words. These tests compare
startup with the readers a test can reach cheaply, and scan the product packages for any other
place that parses the variable without its parser: a read that is lower-cased, case-folded or
compared in the same expression. A read copied into a variable and parsed later is not seen.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from recall.application import generation_artifacts as generation_rescue
from recall.embeddings import Embedder
from recall.application import reasoning_diagnostics
from recall.application.retrieval import startup_retrieval_profile
from recall_mcp.server_lifespan import _rescue_skip_warning
from recall_mcp.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
PRODUCT_PACKAGES = ("recall", "recall_mcp", "recall_agent", "recall_hooks", "recall_rules")

#: Each variable, and the one module allowed to read it.
PARSERS = {
    "RECALL_ROUTING_MODE": "recall/query_class.py",
    "RECALL_SOURCE_CONDITIONING_MODE": "recall/source_conditioning.py",
    "RECALL_ATOMIC_RESCUE_WHEN_MISSING": "recall/atomic_artifact.py",
}

#: Reads that compare the raw value without reading its meaning, as (path, read expression as
#: `ast.unparse` writes it).
NOT_PARSES = {
    # The setup wizard tells a shell's value from the one its previous run wrote to the project
    # `.env` by comparing the two raw strings; the value is then checked by the parser.
    ("recall/wizard/headless.py", "_managed_env_values(config.project_root / '.env').get(WHEN_MISSING_ENV)"),
}

_READ_METHODS = frozenset({"get", "getenv", "pop", "setdefault"})
_NORMALISERS = frozenset({"lower", "casefold", "upper"})


def _outcome(read: Callable[[], object]) -> tuple[str, object]:
    try:
        return ("accepted", read())
    except ValueError as exc:
        return ("refused", str(exc))


def _startup(name: str, raw: str) -> tuple[str, object]:
    return _outcome(lambda: Settings.from_env({name: raw}) and None)


def _refusal(outcome: tuple[str, object]) -> tuple[str, object]:
    """The outcome with an accepted value's reading dropped, for comparing with startup."""
    return outcome if outcome[0] == "refused" else ("accepted", None)


@pytest.mark.parametrize(
    "raw",
    [
        "shadow",
        pytest.param(" Shadow\t", id="padded"),
        "SHADOW",
        pytest.param("", id="empty"),
        "bogus",
        pytest.param("\u017fhadow", id="long-s"),
    ],
)
def test_routing_mode_startup_and_the_search_path_agree(raw: str) -> None:
    """`RECALL_ROUTING_MODE`: the search path's startup profile check refuses exactly what server
    startup refuses, with the same message.
    red_proofs.toml#routing-mode-startup-parses-itself and
    red_proofs.toml#routing-mode-search-path-parses-itself.
    """
    reader = _outcome(lambda: startup_retrieval_profile({"RECALL_ROUTING_MODE": raw}).name)
    assert _refusal(reader) == _startup("RECALL_ROUTING_MODE", raw)


@pytest.mark.parametrize(
    "raw",
    [
        "off",
        pytest.param(" SHADOW ", id="padded"),
        "Shadow",
        pytest.param("", id="empty"),
        "active",
        pytest.param("\u017fhadow", id="long-s"),
    ],
)
def test_source_conditioning_mode_startup_and_the_shadow_sampler_agree(raw: str) -> None:
    """`RECALL_SOURCE_CONDITIONING_MODE`: the reasoning path's shadow sampler reads a value as
    startup does, samples exactly when it reads `shadow`, and refuses with startup's message.
    red_proofs.toml#source-conditioning-sampler-parses-itself.
    """
    env = {
        "RECALL_SOURCE_CONDITIONING_MODE": raw,
        "RECALL_SOURCE_CONDITIONING_SHADOW_SAMPLE_RATE": "1",
    }
    reader = _outcome(lambda: reasoning_diagnostics._source_conditioning_shadow_sampled("q", env))
    startup = _startup("RECALL_SOURCE_CONDITIONING_MODE", raw)
    assert _refusal(reader) == startup
    if startup[0] == "accepted":
        assert reader[1] is (raw.strip().lower() == "shadow")


_WHEN_MISSING_VALUES = [
    "refuse",
    pytest.param(" SKIP ", id="padded"),
    "Skip",
    pytest.param("", id="empty"),
    "skp",
]


@pytest.mark.parametrize("raw", _WHEN_MISSING_VALUES)
def test_when_missing_startup_and_the_startup_warning_agree(raw: str) -> None:
    """`RECALL_ATOMIC_RESCUE_WHEN_MISSING`: the multi-tenant startup warning appears exactly for a
    value startup reads as `skip`, and refuses what startup refuses.
    red_proofs.toml#when-missing-warning-parses-itself.
    """
    env = {"RECALL_ATOMIC_RESCUE_WHEN_MISSING": raw}
    reader = _outcome(lambda: bool(_rescue_skip_warning(None, env)))
    startup = _startup("RECALL_ATOMIC_RESCUE_WHEN_MISSING", raw)
    assert _refusal(reader) == startup
    if startup[0] == "accepted":
        assert reader[1] is (raw.strip().lower() == "skip")


@pytest.mark.parametrize("raw", _WHEN_MISSING_VALUES)
def test_when_missing_startup_and_the_publish_report_agree(
    raw: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`RECALL_ATOMIC_RESCUE_WHEN_MISSING`: after a calibration is published and the rescue
    rebuild fails, the warning retains the rebuild error and retry command. It states the
    effect of a valid policy or includes the same configuration error startup reports.
    red_proofs.toml#when-missing-publish-report-parses-itself and
    red_proofs.toml#publish-warning-retains-invalid-policy.
    """

    def failed_build(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("build failed")

    def no_embedder() -> Embedder:
        raise AssertionError("the build is stubbed, so no embedder is made")

    monkeypatch.setattr(generation_rescue, "ensure_for_promotion", failed_build)
    env = {"RECALL_ATOMIC_RESCUE_WHEN_MISSING": raw}
    status, warning = _outcome(
        lambda: generation_rescue.after_publish("dsn", "acme", "gen_1", no_embedder, env=env)
    )
    assert status == "accepted", warning
    assert isinstance(warning, str)
    assert warning.startswith("WARNING:")
    assert "build failed" in warning
    assert "recall --tenant acme generation rescue gen_1" in warning
    startup_status, error = _startup("RECALL_ATOMIC_RESCUE_WHEN_MISSING", raw)
    if startup_status == "refused":
        assert str(error) in warning
        assert "until the artifact is available" not in warning
    elif raw.strip().lower() == "skip":
        assert "Eligible unscoped searches continue without the rescue" in warning
    else:
        assert "Unscoped searches refuse until the artifact is available" in warning


def _string_constants(tree: ast.Module, value: str) -> set[str]:
    """Module level names bound to `value`, such as `WHEN_MISSING_ENV`."""
    return {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value == value
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _parses(read: ast.expr, parents: Mapping[ast.AST, ast.AST]) -> bool:
    """Whether the expression around `read` lower-cases, case-folds or compares what it read."""
    node: ast.AST = read
    while isinstance(parent := parents.get(node), ast.expr):
        if isinstance(parent, ast.Compare) or (
            isinstance(parent, ast.Attribute) and parent.attr in _NORMALISERS
        ):
            return True
        node = parent
    return False


def _reads(name: str, trees: Mapping[str, ast.Module]) -> list[str]:
    """Every `path:line` in `trees` that reads `name` and parses the value in the same expression,
    except the reads in `NOT_PARSES`."""
    aliases = set().union(*(_string_constants(tree, name) for tree in trees.values()))

    def names_it(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant):
            return node.value == name
        if isinstance(node, ast.Name):
            return node.id in aliases
        return isinstance(node, ast.Attribute) and node.attr in aliases

    found = []
    for path, tree in trees.items():
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args:
                func = node.func
                method = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                reads = method in _READ_METHODS and names_it(node.args[0])
            else:
                reads = (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.ctx, ast.Load)
                    and names_it(node.slice)
                )
            if reads and _parses(node, parents) and (path, ast.unparse(node)) not in NOT_PARSES:
                found.append(f"{path}:{node.lineno}")
    return sorted(found)


@pytest.fixture(scope="module")
def product_trees() -> dict[str, ast.Module]:
    return {
        path.relative_to(ROOT).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for package in PRODUCT_PACKAGES
        for path in sorted((ROOT / package).rglob("*.py"))
    }


@pytest.mark.parametrize("name", sorted(PARSERS))
def test_only_the_parser_reads_the_variable(name: str, product_trees: dict[str, ast.Module]) -> None:
    """No product module reads one of these variables except through its parser, so no reader
    can parse it differently from startup validation. Every `-parses-itself` row of the ledger
    lists it, for example red_proofs.toml#when-missing-search-gate-parses-itself: each puts one
    reader or startup check back on its own parse.
    """
    readers = [
        place for place in _reads(name, product_trees) if not place.startswith(PARSERS[name] + ":")
    ]
    assert readers == []


def test_every_exemption_names_a_read_that_exists(product_trees: dict[str, ast.Module]) -> None:
    """An exemption whose read was edited or removed must go, not linger to excuse a new one."""
    present = {
        (path, ast.unparse(node))
        for path, tree in product_trees.items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert NOT_PARSES <= present


def test_the_scan_finds_a_parsing_reader_and_passes_a_copy() -> None:
    """The scan above is only evidence if it sees a parsing reader, by literal and by constant
    name, and it must not count a read that only copies the value on (the setup wizard writes it
    into each server's environment)."""
    tree = ast.parse(
        "ENV = 'RECALL_ROUTING_MODE'\n"
        "a = env.get('RECALL_ROUTING_MODE', 'shadow').strip().lower()\n"
        "b = str(os.environ[ENV]).casefold() == 'active'\n"
        "c = os.getenv(ENV) != 'shadow'\n"
        "block.env[ENV] = env.get(ENV, 'shadow')\n"
        "d = os.environ.get(ENV, "").strip()\n"
    )
    assert _reads("RECALL_ROUTING_MODE", {"m.py": tree}) == ["m.py:2", "m.py:3", "m.py:4"]
