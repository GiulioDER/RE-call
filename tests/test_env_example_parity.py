"""Every `RECALL_*` variable the code reads is documented in `.env.example`.

`.env.example` is this repo's only enumeration of the deployable configuration surface, and it has
drifted from the code twice in two weeks: once when the OIDC block landed, once when the auth-mode
selector did. Both were caught by an auditor reading the file, which is not a mechanism.

The check is a gate rather than a report because the failure is silent by construction: an operator
provisioning from a template that omits a required variable gets a server that refuses to boot, and
nothing in the template tells them why.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = ROOT / ".env.example"

#: Scoped to the AUTHENTICATION surface, deliberately, and the scope is stated rather than implied.
#:
#: A repo-wide sweep finds ~16 further pre-existing `RECALL_*` variables absent from the template
#: (logging, HNSW tuning, rerank, S3, pool sizing). Documenting those is real work and unrelated to
#: an auth change, so widening this gate here would either bury that decision in an auth PR or,
#: worse, invite an allowlist so large it stops meaning anything. A gate that covers less and says
#: so beats one whose exceptions have eaten it.
_VAR = re.compile(r"\bRECALL_(?:AUTH|OIDC)_[A-Z0-9_]+\b")

#: Variables in that surface deliberately absent from the template, each with its reason.
UNDOCUMENTED_ON_PURPOSE = {
    # Not a variable at all. `auth.py` names it in prose to state that it does NOT exist: there is
    # deliberately no env var accepting a raw token, because env vars leak through
    # /proc/<pid>/environ, `ps e`, container inspection and crash dumps. Documenting it in the
    # template would create the very thing that docstring exists to refuse.
    "RECALL_AUTH_TOKENS",
}


def _referenced_in_code() -> set[str]:
    found: set[str] = set()
    for package in ("recall", "recall_mcp"):
        for path in (ROOT / package).rglob("*.py"):
            found.update(_VAR.findall(path.read_text(encoding="utf-8")))
    # Line-wrapped prose in comments yields fragments such as `RECALL_AUTH_TOKENS` where the
    # `_FILE` continues on the next line. Keep only names the template could plausibly carry.
    return {v for v in found if not v.endswith("_")}


def test_env_example_documents_every_auth_variable_the_code_reads():
    documented = set(_VAR.findall(ENV_EXAMPLE.read_text(encoding="utf-8")))
    missing = sorted(_referenced_in_code() - documented - UNDOCUMENTED_ON_PURPOSE)
    assert not missing, (
        f"{len(missing)} authentication variable(s) are read by the code but absent from "
        f".env.example: {missing}. Add them there, or to UNDOCUMENTED_ON_PURPOSE in this test "
        f"with the reason they are deliberately undocumented."
    )


def test_the_scanner_actually_reads_the_source():
    """The gate is worthless if `_referenced_in_code` returns nothing, and it would still be green.

    An earlier version of this test did set arithmetic over a hardcoded invented name and never
    called the scanner at all: stubbing `_referenced_in_code` to `return set()` left the whole file
    passing. That is precisely the failure this module was written to prevent, committed inside the
    prevention. So assert the scanner finds a name that is definitely in the source.
    """
    referenced = _referenced_in_code()
    assert "RECALL_OIDC_ISSUER" in referenced
    assert "RECALL_AUTH_TOKENS_FILE" in referenced
    assert len(referenced) >= 5, f"the scanner found suspiciously little: {sorted(referenced)}"


def test_the_parity_check_fails_on_a_genuinely_undocumented_variable(tmp_path, monkeypatch):
    """End to end: an undocumented auth variable in a scanned file must trip the gate.

    Exercises the real scan over a real file rather than simulating the set difference, so a dead
    scanner, a broken regex and a too-greedy allowlist each show up here.
    """
    package = tmp_path / "recall_mcp"
    package.mkdir()
    (package / "planted.py").write_text(
        'CONFIG = os.environ["RECALL_AUTH_UNDOCUMENTED_KNOB"]\n', encoding="utf-8"
    )
    monkeypatch.setattr("tests.test_env_example_parity.ROOT", tmp_path)

    missing = sorted(_referenced_in_code() - UNDOCUMENTED_ON_PURPOSE)
    assert "RECALL_AUTH_UNDOCUMENTED_KNOB" in missing


@pytest.mark.parametrize(
    "required",
    [
        "RECALL_OIDC_ISSUER",
        "RECALL_OIDC_AUDIENCE",
        "RECALL_OIDC_TENANTS",
        "RECALL_OIDC_SUBJECT_TENANTS",
        "RECALL_OIDC_TRUST_TENANT_CLAIM",
        "RECALL_AUTH_MODE",
        "RECALL_AUTH_TOKENS_FILE",
    ],
)
def test_the_authentication_surface_is_documented(required):
    """Named individually as well as swept: these are the ones whose absence stops a boot."""
    assert required in ENV_EXAMPLE.read_text(encoding="utf-8")


#: A SECOND bounded surface, added rather than widening the auth gate above.
#:
#: The reasoning family drifted exactly the way the auth block did, and worse: `.env.example` and
#: the setup wizard documented `RECALL_REASONING` and `RECALL_REASONING_MODEL` as the way to turn
#: retrieval reasoning on, while the runtime read `RECALL_REASONING_EXPANSION` and the `_EXPANSION_`
#: family and no code read the documented pair at all. Setting what the template told you to set
#: enabled nothing, silently, and an audit found it by reading both sides. That is the same
#: "caught by a person, which is not a mechanism" failure this file was written for.
#:
#: Scoped, and the scope is stated: this covers `RECALL_REASONING*` only. It deliberately does not
#: become a repo-wide sweep, for the reason given above the auth gate.
_REASONING_VAR = re.compile(r"\bRECALL_REASONING[A-Z0-9_]*\b")

#: Reasoning names deliberately absent from the template, each with its reason.
REASONING_UNDOCUMENTED_ON_PURPOSE = {
    # The retired enable flag. It survives in `recall/setup.py` only inside a comment that exists
    # to say it is NOT the flag the runtime reads, so documenting it in the template would
    # reintroduce the very confusion that comment was written to end. No runtime reads it:
    #     grep -rn 'RECALL_REASONING\b' recall/ recall_mcp/ --include=*.py
    "RECALL_REASONING",
    # The retired model id (#1406). `recall/reasoning_expansion.py` names it only to refuse it:
    # an old config that sets it with expansion on is told it is no longer read. Documenting it
    # would offer a setting that does nothing.
    "RECALL_REASONING_MODEL",
}


def _reasoning_referenced_in_code() -> set[str]:
    found: set[str] = set()
    for package in ("recall", "recall_mcp"):
        for path in (ROOT / package).rglob("*.py"):
            found.update(_REASONING_VAR.findall(path.read_text(encoding="utf-8")))
    return {v for v in found if not v.endswith("_")}


def test_env_example_documents_every_reasoning_variable_the_code_reads():
    documented = set(_REASONING_VAR.findall(ENV_EXAMPLE.read_text(encoding="utf-8")))
    missing = sorted(
        _reasoning_referenced_in_code() - documented - REASONING_UNDOCUMENTED_ON_PURPOSE
    )
    assert not missing, (
        f"{len(missing)} reasoning variable(s) are read by the code but absent from "
        f".env.example: {missing}. Add them there, or to REASONING_UNDOCUMENTED_ON_PURPOSE in "
        f"this test with the reason they are deliberately undocumented."
    )


_JUDGE_BLOCK = re.compile(
    r"^# Optional answerability judge\b.*?^# RECALL_ANSWERABILITY_JUDGE=0$", re.MULTILINE | re.DOTALL
)

#: The settings that decide, beside the flag itself, whether `recall search` is judged.
_JUDGE_PREREQUISITES = {"OPENROUTER_API_KEY", "RECALL_SOURCE_POLICY_FILE", "RECALL_EGRESS_ALLOWED"}


def test_the_answerability_judge_block_names_every_setting_it_needs():
    """With a source policy set, the judge stays off until egress is allowed.

    Red proof, 2026-12-25, against `.env.example` at 402bf2a0d: failed on the last assertion,
    missing `RECALL_EGRESS_ALLOWED` and `RECALL_SOURCE_POLICY_FILE`. No row can hold it: a target
    must parse as Python.
    """
    block = _JUDGE_BLOCK.search(ENV_EXAMPLE.read_text(encoding="utf-8"))
    assert block, "the answerability judge block was not found in .env.example"
    missing = sorted(_JUDGE_PREREQUISITES - set(re.findall(r"\b[A-Z][A-Z0-9_]+\b", block.group())))
    assert not missing, f"the answerability judge block of .env.example does not name: {missing}"


def test_environment_docs_distinguish_mcp_setup_from_in_process_judge_settings():
    environment_doc = (ROOT / "docs" / "ENVIRONMENT.md").read_text(encoding="utf-8")
    block = _JUDGE_BLOCK.search(environment_doc)
    assert block, "the answerability judge block was not found in docs/ENVIRONMENT.md"
    prose = " ".join(line.removeprefix("# ") for line in block.group().splitlines())
    _, marker, setup_note = prose.partition("The server `recall setup` registers")
    assert marker, "the answerability judge block must explain the registered MCP server's setup"
    assert "only the CLI commands can use the judge" not in setup_note, (
        "RecallAgentMemory can use the judge independently of the registered MCP server"
    )
    assert re.search(r"RecallAgentMemory.{0,80}\bown environment\b", setup_note), (
        "the setup note must explain where RecallAgentMemory reads its judge settings"
    )


_HTTPS_RULE = re.compile(r"A non-loopback base URL must be https\b.*?HTTP_PROXY\.")

#: The clients that send a key and refuse a plain http base URL, as `docs/ENVIRONMENT.md` lists them.
_HTTPS_RULE_CLIENTS = {
    "openrouter",
    "proof provider",
    "query expansion",
    "compiled graph",
    "supersession arbiter",
    "openai extraction engine",
}


def test_the_https_rule_names_every_client_that_follows_it():
    """An operator reading the rule for base URLs sees each client it applies to.

    Red proof, 2026-12-27, against `.env.example` at ec5d3cc93: failed on the last assertion,
    missing `compiled graph`, `openai extraction engine` and `supersession arbiter`. No row can hold
    it: a target must parse as Python.
    """
    unwrapped = re.sub(r"\s*\n#\s*", " ", ENV_EXAMPLE.read_text(encoding="utf-8"))
    rule = _HTTPS_RULE.search(unwrapped)
    assert rule, "the https rule for base URLs was not found in .env.example"
    missing = sorted(client for client in _HTTPS_RULE_CLIENTS if client not in rule.group())
    assert not missing, f"the https rule of .env.example does not name: {missing}"


_HOSTED_RERANK_BLOCK = re.compile(
    r"^# Hosted re-ranker:.*?(?=^# Code reranker profile:$)", re.MULTILINE | re.DOTALL
)

#: The switch of the hosted re-ranker, and the source policy that limits who it serves.
_HOSTED_RERANK_SETTINGS = {"RECALL_RERANK", "RECALL_RERANK_MODEL", "RECALL_SOURCE_POLICY_FILE"}

_VISION_RERANK_BLOCK = re.compile(
    r"^# Vision ordering sends\b.*?^# RECALL_VISION_RERANK_MAX_CALLS_PER_MIN=60$",
    re.MULTILINE | re.DOTALL,
)

#: The switch of the vision ordering, and the source policy that limits who it serves.
_VISION_RERANK_SETTINGS = {"RECALL_VISION_RERANK", "RECALL_SOURCE_POLICY_FILE"}


@pytest.mark.parametrize(
    ("name", "pattern", "settings"),
    [
        ("hosted re-ranker", _HOSTED_RERANK_BLOCK, _HOSTED_RERANK_SETTINGS),
        ("vision ordering", _VISION_RERANK_BLOCK, _VISION_RERANK_SETTINGS),
    ],
    ids=["hosted-reranker", "vision-ordering"],
)
def test_a_block_that_sends_text_out_names_its_switch_and_the_source_policy(
    name, pattern, settings
):
    """An operator reading the block sees the switch and the source policy, not every egress setting.

    Red proof, 2026-12-26, against `.env.example` at ca4c0adce: failed on the assertion, missing
    `RECALL_RERANK`, `RECALL_RERANK_MODEL` and `RECALL_SOURCE_POLICY_FILE`. The vision ordering case,
    2026-12-26, against `.env.example` at 0a331dff4: failed on the assertion, missing
    `RECALL_SOURCE_POLICY_FILE`. No row can hold either: a target must parse as Python.
    """
    block = pattern.search(ENV_EXAMPLE.read_text(encoding="utf-8"))
    named = set(re.findall(r"\bRECALL_[A-Z0-9_]+\b", block.group())) if block else set()
    missing = sorted(settings - named)
    assert not missing, f"the {name} block of .env.example does not name: {missing}"
