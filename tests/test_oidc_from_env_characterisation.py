"""Characterisation of `oidc_validator_from_env`, pinned before it was split into steps.

The refusals here were reached by no other test: an unconfigured block, a missing audience, an
algorithm list that names nothing, and a numeric setting that is not a positive integer. Each
asserts the literal outcome observed on the unsplit function.
"""

from __future__ import annotations

import pytest

from recall_mcp.oidc import oidc_validator_from_env

BASE = {
    "RECALL_OIDC_ISSUER": "https://idp.example",
    "RECALL_OIDC_AUDIENCE": "recall",
    "RECALL_OIDC_TENANTS": "acme",
    "RECALL_OIDC_TRUST_TENANT_CLAIM": "1",
}


def _refusal(base: dict[str, str] = BASE, **changes: str) -> str:
    env = {**base, **changes}
    try:
        validator = oidc_validator_from_env(env)
    except Exception as exc:  # noqa: BLE001 (the test reports whichever refusal was raised)
        return f"{type(exc).__name__}: {exc}"
    return "configured" if validator is not None else "unconfigured"


def test_no_oidc_block_builds_no_validator() -> None:
    """An environment with no `RECALL_OIDC_*` key is not an OIDC deployment.

    red_proofs.toml#oidc-from-env-unconfigured-builds-validator
    """
    assert _refusal({}) == "unconfigured"
    assert _refusal() == "configured"


def test_missing_audience_is_refused() -> None:
    """An issuer without an audience refuses to boot.

    red_proofs.toml#oidc-from-env-audience-optional
    """
    assert _refusal(RECALL_OIDC_AUDIENCE="  ") == (
        "AuthConfigError: RECALL_OIDC_ISSUER is set, so RECALL_OIDC_AUDIENCE is required. It is "
        "the audience this server accepts; without it any token the IdP issued for any of its "
        "clients would verify here, and that token's tenant claim would become this server's "
        "isolation boundary."
    )


def test_algorithm_list_naming_nothing_is_refused() -> None:
    """A set algorithm list of only separators names no algorithm and refuses.

    red_proofs.toml#oidc-from-env-empty-algorithms-default
    """
    assert _refusal(RECALL_OIDC_ALGORITHMS=" , ") == (
        "AuthConfigError: RECALL_OIDC_ALGORITHMS is set but names no algorithm. Unset it to "
        "accept the defaults (RS256, RS384, RS512, ES256, ES384, PS256, PS384, PS512); an empty "
        "list rejects every token."
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RECALL_OIDC_JWKS_REFRESH_SECONDS", "soon"),
        ("RECALL_OIDC_JWKS_REFRESH_SECONDS", "0"),
        ("RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS", "-5"),
        ("RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS", "1.5"),
    ],
)
def test_numeric_setting_must_be_a_positive_integer(name: str, value: str) -> None:
    """A refresh interval or lifetime cap that is not a positive integer refuses, naming it.

    red_proofs.toml#oidc-from-env-zero-accepted
    """
    assert _refusal(**{name: value}) == f"AuthConfigError: {name} must be a positive integer"
