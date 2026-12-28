from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from recall.ops.secrets import AwsSecretsManagerProvider
from recall_mcp.settings import (
    ENVIRONMENT_SCHEMA,
    Settings,
    activate_runtime_settings,
    bootstrap_settings,
    render_env_example,
    reset_runtime_settings,
    runtime_environment,
)


def test_settings_is_immutable_and_parses_the_canonical_region() -> None:
    settings = Settings.from_env({"RECALL_AWS_REGION": "eu-west-1"})

    assert settings.aws_region == "eu-west-1"
    with pytest.raises((AttributeError, TypeError)):
        settings.port = 9000  # type: ignore[misc]


@pytest.mark.parametrize("destination", ["RECALL_ENV", "RECALL_TRUST_MODE", "RECALL_PROVIDER_SECRET"])
def test_secret_mapping_rejects_security_and_legacy_destinations(destination: str) -> None:
    raw = json.dumps({destination: "secret/name"})

    with pytest.raises(ValueError, match="forbidden destination"):
        Settings.from_env({"RECALL_AWS_SECRET_MAPPING": raw})


def test_bootstrap_resolves_secrets_once_without_mutating_process_environment(monkeypatch) -> None:
    class Secret:
        def __init__(self, value: str, version_id: str) -> None:
            self.value = value
            self.version_id = version_id

    class Provider:
        calls = 0

        def resolve_env(self, mapping):
            self.calls += 1
            return {destination: Secret("resolved", "v1") for destination in mapping}

    provider = Provider()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = bootstrap_settings(
        {
            "RECALL_AWS_SECRET_MAPPING": json.dumps(
                {"OPENROUTER_API_KEY": "recall/provider"}
            ),
            "RECALL_AWS_REGION": "eu-west-1",
        },
        secret_provider=provider,
    )

    assert provider.calls == 1
    assert settings.env["OPENROUTER_API_KEY"] == "resolved"
    assert settings.secret_versions == {"OPENROUTER_API_KEY": "v1"}


def test_bootstrap_does_not_mutate_the_real_process_environment(monkeypatch) -> None:
    """Secret resolution must stay inside the bootstrap snapshot.

    Invariant: calling ``bootstrap_settings`` without an explicit environment mapping leaves the
    real process environment byte-for-byte equivalent as a key/value mapping. Targeted production
    symbol: ``bootstrap_settings``. Red proof receipt: mutating ``source`` to ``os.environ`` at
    the secret assignment loop makes this node fail because ``OPENROUTER_API_KEY`` is added to the
    process environment; the production implementation is restored afterward.
    """

    class Secret:
        value = "resolved"
        version_id = "v1"

    class Provider:
        def resolve_env(self, mapping):
            return {destination: Secret() for destination in mapping}

    monkeypatch.setenv(
        "RECALL_AWS_SECRET_MAPPING",
        json.dumps({"OPENROUTER_API_KEY": "recall/provider"}),
    )
    monkeypatch.setenv("RECALL_AWS_REGION", "eu-west-1")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    before = dict(os.environ)

    settings = bootstrap_settings(secret_provider=Provider())

    assert settings.env["OPENROUTER_API_KEY"] == "resolved"
    assert dict(os.environ) == before


def test_ecs_bootstrap_tags_the_loaded_secret_version(monkeypatch) -> None:
    """red_proofs.toml#ecs-bootstrap-tags-loaded-secret-version"""
    arn = "arn:aws:secretsmanager:eu-west-1:123456789012:secret:fixture"
    destination = "OPENROUTER_API_KEY"
    version_id = "fixture-version"
    task_arn = "arn:aws:ecs:eu-west-1:123456789012:task:fixture"

    secret_client = Mock()
    secret_client.get_secret_value.return_value = {
        "SecretString": "fixture-value",
        "VersionId": version_id,
        "ARN": arn,
    }
    secret_client.describe_secret.return_value = {
        "VersionIdsToStages": {version_id: ["AWSCURRENT"]}
    }
    ecs_client = Mock()
    session = Mock()
    session.client.side_effect = {"secretsmanager": secret_client, "ecs": ecs_client}.__getitem__
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(session=SimpleNamespace(
        Session=Mock(return_value=session),
    )))
    monkeypatch.setattr(
        "recall.ops.secrets.urlopen",
        Mock(return_value=BytesIO(json.dumps({"TaskARN": task_arn}).encode())),
    )

    settings = bootstrap_settings(
        {
            "RECALL_AWS_SECRET_MAPPING": json.dumps({destination: "fixture"}),
            "RECALL_SECRET_VERSION_SECRETS": json.dumps({destination: arn}),
            "ECS_CONTAINER_METADATA_URI_V4": "http://metadata.example",
        },
        secret_provider=AwsSecretsManagerProvider(client=secret_client),
    )

    assert settings.secret_versions == {destination: version_id}
    ecs_client.tag_resource.assert_called_once_with(
        resourceArn=task_arn,
        tags=[{"key": f"recall:secret-version:{destination}", "value": version_id}],
    )
    secret_client.get_secret_value.assert_called_once_with(SecretId="fixture")
    secret_client.describe_secret.assert_not_called()


def test_runtime_environment_uses_the_active_immutable_snapshot() -> None:
    """Regression proof: mutating ``runtime_environment`` to return ``os.environ`` fails here.

    Invariant: request code must see the immutable bootstrap snapshot, not a later process
    environment mutation. Targeted production symbol: ``runtime_environment``.
    """
    settings = Settings.from_env({"RECALL_ROUTING_MODE": "active"})
    token = activate_runtime_settings(settings)
    try:
        assert runtime_environment()["RECALL_ROUTING_MODE"] == "active"
    finally:
        reset_runtime_settings(token)


def test_settings_snapshot_does_not_follow_later_process_environment_changes(monkeypatch) -> None:
    """Settings remain per-server snapshots after unrelated process environment changes."""
    settings = Settings.from_env({"RECALL_MCP_TOOLS": "search", "RECALL_TENANT": "tenant-a"})
    monkeypatch.setenv("RECALL_MCP_TOOLS", "recall_forget")
    monkeypatch.setenv("RECALL_TENANT", "tenant-b")

    assert settings.env["RECALL_MCP_TOOLS"] == "search"
    assert settings.tenant == "tenant-a"


def test_aws_provider_uses_the_canonical_region_name(monkeypatch) -> None:
    monkeypatch.setenv("RECALL_AWS_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    provider = AwsSecretsManagerProvider(client=object())
    assert provider._region_name == "eu-west-1"


def test_generated_environment_reference_comes_from_the_schema() -> None:
    assert "RECALL_AWS_REGION" in render_env_example()
    assert "OPENROUTER_API_KEY" in render_env_example()
    assert "RECALL_PROVIDER_SECRET" not in render_env_example()
    document = (Path(__file__).resolve().parents[1] / "docs" / "ENVIRONMENT_GENERATED.md").read_text(
        encoding="utf-8"
    )
    assert document.endswith(render_env_example() + "\n")


def test_generated_egress_setting_describes_the_environment_context() -> None:
    """The egress setting covers the access context that multiple hosted features use.

    red_proofs.toml#egress-setting-description-judge-only"""
    setting = next(line for line in render_env_example().splitlines() if line.startswith("# RECALL_EGRESS_ALLOWED="))
    assert "access contexts built from the environment" in setting and "hosted features" in setting, (
        "the generated reference must describe the general egress permission"
    )


def test_env_docs_generator_reads_its_own_checkout(tmp_path) -> None:
    """`python scripts/generate_env_docs.py` writes the reference from the checkout it sits in, even
    when another checkout's `recall_mcp` is importable, as an editable install makes it.
    red_proofs.toml#env-docs-generator-reads-another-checkout"""
    own, other = tmp_path / "own", tmp_path / "other"
    for checkout in (own, other):
        package = checkout / "recall_mcp"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "settings.py").write_text(
            f"def render_env_example():\n    return 'from {checkout.name}'\n", encoding="utf-8"
        )
    (own / "docs").mkdir()
    script = own / "scripts" / "generate_env_docs.py"
    script.parent.mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts" / script.name, script)

    subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(other)},
        check=True,
        timeout=60,
    )

    document = (own / "docs" / "ENVIRONMENT_GENERATED.md").read_text(encoding="utf-8")
    assert document.endswith("\n\nfrom own\n")


def test_stated_fact_sources_is_in_the_schema() -> None:
    """ENV-005 (CCA facts deferred pass, PR 1176): the MCP index path reads
    `RECALL_STATED_FACT_SOURCES` (`recall_mcp/indexing.py` via `recall.stated_facts`), so it must
    be in the schema that generates the operator reference.

    Red proof (2026-11-18): with its `EnvironmentSpec` in `recall_mcp.settings.ENVIRONMENT_SCHEMA`
    renamed (so the schema no longer held the name), this test failed with an AssertionError.
    """
    from recall.stated_facts import STATED_FACT_SOURCES_ENV

    names = {spec.name for spec in ENVIRONMENT_SCHEMA}
    assert STATED_FACT_SOURCES_ENV in names
    assert f"# {STATED_FACT_SOURCES_ENV}=" in render_env_example()


def test_documented_voyage_timeout_reaches_the_contextual_provider(monkeypatch) -> None:
    """ENV-001: an operator can discover the timeout and configure the actual provider.

    Red proof: with the pre-fix ENVIRONMENT_SCHEMA, this exact node fails the
    missing-schema assertion below. After documenting the setting, the generated reference
    and example must agree, and their default must reach the real Context 4 factory/registry
    path. Only the HTTP client and optional tokenizer download are replaced with offline ports.
    """
    name = "RECALL_VOYAGE_TIMEOUT_SECONDS"
    spec = next((item for item in ENVIRONMENT_SCHEMA if item.name == name), None)
    assert spec is not None, "Voyage request timeout is absent from the canonical environment schema"

    rendered = render_env_example()
    assignment = re.search(rf"^# {name}=(\S+)\s+# ", rendered, re.MULTILINE)
    assert assignment is not None, "the generated operator reference omits the timeout default"
    documented_default = assignment.group(1)
    assert documented_default == spec.default
    assert float(documented_default) == 60.0
    root = Path(__file__).resolve().parents[1]
    document = (root / "docs" / "ENVIRONMENT_GENERATED.md").read_text(encoding="utf-8")
    assert document.endswith(rendered + "\n")
    example = (root / ".env.example").read_text(encoding="utf-8")
    example_assignment = re.search(rf"^# {name}=(\S+)", example, re.MULTILINE)
    assert example_assignment is not None, "the maintained example omits the timeout override"
    assert example_assignment.group(1) == documented_default

    import sys
    import types

    from recall.model_factories import make_embedder
    from tests.test_hosted_embedding_profiles import _StubVoyageClient

    monkeypatch.setitem(sys.modules, "voyageai", types.ModuleType("voyageai"))
    monkeypatch.setattr("recall._voyage_http.Client", _StubVoyageClient)
    monkeypatch.setattr("recall.embedding_providers.voyage._voyage_token_counter", lambda _model: None)
    monkeypatch.setattr(_StubVoyageClient, "width", 1024, raising=False)
    monkeypatch.setattr(_StubVoyageClient, "calls", [])
    for configured in (None, documented_default, "12.5"):
        environment = {
            "RECALL_EMBEDDER": "voyage-context",
            "RECALL_EMBED_PROFILE": "voyage-context-4-v1",
            "VOYAGE_API_KEY": "offline-test-key",
        }
        if configured is not None:
            environment[name] = configured
        settings = Settings.from_env(environment)
        embedder = make_embedder(settings.embedder, env=dict(settings.env))
        assert embedder._client.timeout == float(configured or documented_default)
        assert embedder.dim == 1024


def _generated_environment_defaults() -> list[tuple[str, str]]:
    defaults: list[tuple[str, str]] = []
    for line in render_env_example().splitlines():
        match = re.fullmatch(r"# ([A-Z][A-Z0-9_]*)=(.*?)\s+# .+", line)
        if match and match.group(2):
            defaults.append((match.group(1), match.group(2)))
    assert defaults == [
        (spec.name, spec.default) for spec in ENVIRONMENT_SCHEMA if spec.default
    ]
    return defaults


@pytest.mark.parametrize("name, default", _generated_environment_defaults())
def test_every_generated_default_is_accepted_by_settings_parser(name: str, default: str) -> None:
    """Regression proof for generated configuration reaching the real bootstrap parser.

    Invariant: every nonempty default emitted by ``render_env_example`` is accepted by
    ``Settings.from_env``. Targeted production symbols: ``ENVIRONMENT_SCHEMA``,
    ``render_env_example``, and ``Settings.from_env``. Red proof receipt: changing the
    ``RECALL_MCP_STATELESS`` schema default from ``1`` to ``auto`` must fail this node with
    the parser's ``is not a boolean`` error; the production default is restored afterward.
    """
    try:
        Settings.from_env({name: default})
    except ValueError as exc:
        pytest.fail(f"generated default {name}={default!r} is rejected: {exc}")


def test_the_token_lifetime_default_is_the_one_the_validator_applies() -> None:
    """ENV-006 (CCA run 20261030T101709Z): the documented default must be the applied one.

    The schema documented RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS=900 while an unset value applies
    no cap, so an operator reading the reference believed long-lived tokens were refused.
    Red proof: failed on 7846116b9, where recall_mcp.settings.ENVIRONMENT_SCHEMA gave the key the
    default "900", with AssertionError on the schema default.
    """
    from recall_mcp.oidc import oidc_validator_from_env

    spec = next(s for s in ENVIRONMENT_SCHEMA if s.name == "RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS")
    assert spec.default == ""
    assert "no cap" in spec.description
    env = {
        "RECALL_OIDC_ISSUER": "https://issuer.example.test",
        "RECALL_OIDC_AUDIENCE": "recall",
        "RECALL_OIDC_TENANTS": "tenant-a",
        "RECALL_OIDC_SUBJECT_TENANTS": "svc:tenant-a",
    }
    validator = oidc_validator_from_env(env)
    assert validator is not None and validator.config.max_token_lifetime_s is None
    validator = oidc_validator_from_env({**env, "RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS": "600"})
    assert validator is not None and validator.config.max_token_lifetime_s == 600
