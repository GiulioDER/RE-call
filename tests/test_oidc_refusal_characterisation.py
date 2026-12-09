"""Every refusal `OidcValidator.validate` and `OidcConfig` can raise, by type and exact message.

The neighbouring OIDC tests assert the `reason` slug of each attack. These pin the rest of the
contract an operator and a client read: the exception class, the full message, and which check
answers first when a token or a configuration fails more than one. A refactor of either function
that reorders its checks or rewords a refusal fails here by name.

The signing keys are generated per test module and never leave memory.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt.algorithms import ECAlgorithm, RSAAlgorithm

from recall_mcp.oidc import (
    IdentityProviderUnavailable,
    OidcConfig,
    OidcValidator,
    TokenRejected,
)

ISSUER = "https://idp.example.com"
AUDIENCE = "recall-api"


@dataclass(frozen=True)
class _Keys:
    rsa_private: Any
    other_rsa_private: Any
    ec_private: Any
    jwks: dict


@pytest.fixture(scope="module")
def keys() -> _Keys:
    rsa_private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ec_private = ec.generate_private_key(ec.SECP256R1())
    rsa_jwk = json.loads(RSAAlgorithm.to_jwk(rsa_private.public_key()))
    rsa_jwk.update({"kid": "key-1", "use": "sig"})
    ec_jwk = json.loads(ECAlgorithm.to_jwk(ec_private.public_key()))
    ec_jwk.update({"kid": "ec-1", "use": "sig"})
    return _Keys(rsa_private, other, ec_private, {"keys": [rsa_jwk, ec_jwk]})


class _Absent:
    pass


_ABSENT = _Absent()


def _claims(**overrides: Any) -> dict[str, Any]:
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "nbf": now,
        "exp": now + 300,
        "sub": "user-1",
        "tenant": "acme",
        "scope": "recall:read",
    }
    claims.update(overrides)
    return {k: v for k, v in claims.items() if v is not _ABSENT}


def _signed(private: Any, *, kid: str | None = "key-1", alg: str = "RS256", **overrides: Any) -> str:
    headers = {} if kid is None else {"kid": kid}
    return jwt.encode(_claims(**overrides), private, algorithm=alg, headers=headers)


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _hand_built(header: dict[str, Any]) -> str:
    """A token whose header PyJWT would never emit; its signature is never reached."""
    return f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(_claims()).encode())}.c2ln"


def _refusal(call: Callable[[], object]) -> BaseException | None:
    try:
        call()
    except Exception as exc:  # BROAD-CATCH: the test asserts the exact class caught here
        return exc
    return None


@dataclass(frozen=True)
class _Case:
    token: Callable[[_Keys], object]
    expected_type: type[Exception]
    expected_message: str
    config: dict[str, Any] = field(default_factory=dict)
    clock_offset_s: float = 0.0
    fetcher_fails: bool = False


def _now() -> int:
    return int(time.time())


VALIDATE_CASES: dict[str, _Case] = {
    "empty token": _Case(
        lambda k: "   ", TokenRejected, "malformed: empty bearer token"
    ),
    "non-string token": _Case(
        lambda k: 42, TokenRejected, "malformed: empty bearer token"
    ),
    "undecodable header": _Case(
        lambda k: "not-a-jwt", TokenRejected, "malformed: token header is not decodable"
    ),
    "symmetric algorithm": _Case(
        lambda k: _hand_built({"alg": "HS256", "kid": "key-1"}),
        TokenRejected,
        "algorithm_not_allowed: alg 'HS256' is not allowed",
    ),
    "non-string algorithm": _Case(
        lambda k: _hand_built({"alg": 5, "kid": "key-1"}),
        TokenRejected,
        "algorithm_not_allowed: alg 'int' is not allowed",
    ),
    "algorithm checked before the key id": _Case(
        lambda k: _hand_built({"alg": "none"}),
        TokenRejected,
        "algorithm_not_allowed: alg 'none' is not allowed",
    ),
    "missing key id": _Case(
        lambda k: _signed(k.rsa_private, kid=None),
        TokenRejected,
        "missing_kid: token header carries no key id",
    ),
    "unknown key id": _Case(
        lambda k: _signed(k.rsa_private, kid="nobody"),
        TokenRejected,
        "unknown_kid: no published key matches this token's key id",
    ),
    "RSA algorithm against an EC key": _Case(
        lambda k: _signed(k.rsa_private, kid="ec-1"),
        TokenRejected,
        "algorithm_not_allowed: algorithm does not match the key type",
    ),
    "EC algorithm against an RSA key": _Case(
        lambda k: _signed(k.ec_private, kid="key-1", alg="ES256"),
        TokenRejected,
        "algorithm_not_allowed: algorithm does not match the key type",
    ),
    "expired": _Case(
        lambda k: _signed(k.rsa_private, exp=_now() - 3600, iat=_now() - 7200, nbf=_now() - 7200),
        TokenRejected,
        "expired: token expiry is in the past",
    ),
    "not before in the future": _Case(
        lambda k: _signed(k.rsa_private, nbf=_now() + 3600, exp=_now() + 7200),
        TokenRejected,
        "not_yet_valid: token is not valid yet",
    ),
    "wrong audience": _Case(
        lambda k: _signed(k.rsa_private, aud="another-api"),
        TokenRejected,
        "bad_audience: audience does not match",
    ),
    "wrong issuer": _Case(
        lambda k: _signed(k.rsa_private, iss="https://evil.example.com"),
        TokenRejected,
        "bad_issuer: issuer does not match",
    ),
    "missing expiry": _Case(
        lambda k: _signed(k.rsa_private, exp=_ABSENT),
        TokenRejected,
        "missing_expiry: required claim 'exp' is absent",
    ),
    "missing issuer claim": _Case(
        lambda k: _signed(k.rsa_private, iss=_ABSENT),
        TokenRejected,
        "missing_claim: required claim 'iss' is absent",
    ),
    "signed by another key": _Case(
        lambda k: _signed(k.other_rsa_private),
        TokenRejected,
        "bad_signature: signature does not verify",
    ),
    "issued-at that is not a number": _Case(
        lambda k: _signed(k.rsa_private, iat="soon"),
        TokenRejected,
        "invalid: token failed validation",
    ),
    "forgery naming an unprovisioned tenant answers the signature first": _Case(
        lambda k: _signed(k.other_rsa_private, tenant="initech"),
        TokenRejected,
        "bad_signature: signature does not verify",
        config={"allowed_tenants": frozenset({"acme"})},
    ),
    "multi-audience token without azp": _Case(
        lambda k: _signed(k.rsa_private, aud=[AUDIENCE, "another-api"]),
        TokenRejected,
        "bad_audience: multi-audience token is not authorised to this party",
    ),
    "azp answers before the tenant": _Case(
        lambda k: _signed(k.rsa_private, aud=[AUDIENCE, "another-api"], tenant=_ABSENT),
        TokenRejected,
        "bad_audience: multi-audience token is not authorised to this party",
    ),
    "lifetime policy without issued-at": _Case(
        lambda k: _signed(k.rsa_private, iat=_ABSENT),
        TokenRejected,
        "malformed_expiry: token lifetime claims are invalid",
        config={"max_token_lifetime_s": 900},
    ),
    "lifetime policy with expiry before issued-at": _Case(
        lambda k: _signed(k.rsa_private, iat=_now() + 200, nbf=_now(), exp=_now() + 100),
        TokenRejected,
        "malformed_expiry: token lifetime claims are invalid",
        config={"max_token_lifetime_s": 900, "clock_skew_s": 1000},
    ),
    "lifetime policy with issued-at ahead of our clock": _Case(
        lambda k: _signed(k.rsa_private),
        TokenRejected,
        "not_yet_valid: token issued-at time is in the future",
        config={"max_token_lifetime_s": 900},
        clock_offset_s=-1000.0,
    ),
    "lifetime longer than policy": _Case(
        lambda k: _signed(k.rsa_private),
        TokenRejected,
        "token_lifetime_too_long: token lifetime exceeds deployment policy",
        config={"max_token_lifetime_s": 100},
    ),
    "lifetime answers before the tenant": _Case(
        lambda k: _signed(k.rsa_private, iat=_ABSENT, tenant=_ABSENT),
        TokenRejected,
        "malformed_expiry: token lifetime claims are invalid",
        config={"max_token_lifetime_s": 900},
    ),
    "missing tenant": _Case(
        lambda k: _signed(k.rsa_private, tenant=_ABSENT),
        TokenRejected,
        "missing_tenant: claim 'tenant' is absent or empty; an empty tenant is not a tenant",
    ),
    "padded tenant": _Case(
        lambda k: _signed(k.rsa_private, tenant=" acme"),
        TokenRejected,
        "malformed_tenant: tenant claim has leading or trailing whitespace",
    ),
    "unprovisioned tenant": _Case(
        lambda k: _signed(k.rsa_private, tenant="initech"),
        TokenRejected,
        "tenant_not_allowed: the token is genuine, but names a tenant this deployment did not "
        "provision",
        config={"allowed_tenants": frozenset({"acme"})},
    ),
    "tenant allowlist answers before the subject binding": _Case(
        lambda k: _signed(k.rsa_private, tenant="initech", sub=_ABSENT),
        TokenRejected,
        "tenant_not_allowed: the token is genuine, but names a tenant this deployment did not "
        "provision",
        config={
            "allowed_tenants": frozenset({"acme"}),
            "subject_tenants": {"user-1": frozenset({"acme"})},
        },
    ),
    "binding without a subject": _Case(
        lambda k: _signed(k.rsa_private, sub=_ABSENT),
        TokenRejected,
        "missing_subject: a subject-to-tenant binding is configured, so `sub` is required",
        config={"subject_tenants": {"user-1": frozenset({"acme"})}},
    ),
    "unbound subject": _Case(
        lambda k: _signed(k.rsa_private, sub="user-2"),
        TokenRejected,
        "subject_not_bound: this subject is not bound to any tenant in this deployment",
        config={"subject_tenants": {"user-1": frozenset({"acme"})}},
    ),
    "subject bound elsewhere": _Case(
        lambda k: _signed(k.rsa_private, tenant="acme"),
        TokenRejected,
        "subject_tenant_mismatch: this subject is not bound to the tenant its token names",
        config={"subject_tenants": {"user-1": frozenset({"globex"})}},
    ),
    "subject binding answers before the expiry representation": _Case(
        lambda k: _signed(k.rsa_private, sub="user-2", exp=_now() * 1000),
        TokenRejected,
        "subject_not_bound: this subject is not bound to any tenant in this deployment",
        config={"subject_tenants": {"user-1": frozenset({"acme"})}},
    ),
    "expiry in milliseconds": _Case(
        lambda k: _signed(k.rsa_private, exp=_now() * 1000),
        TokenRejected,
        "malformed_expiry: exp is not a representable epoch-second value (milliseconds, perhaps?)",
    ),
    "identity provider unreachable": _Case(
        lambda k: _signed(k.rsa_private),
        IdentityProviderUnavailable,
        "jwks_unavailable: identity provider unreachable and cached keys are stale",
        fetcher_fails=True,
    ),
}


def _validator(keys: _Keys, case: _Case) -> OidcValidator:
    def fetch() -> dict:
        if case.fetcher_fails:
            raise OSError("connection refused")
        return keys.jwks

    return OidcValidator(
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, **case.config),
        _jwks_fetcher=fetch,
        _clock=lambda: time.time() + case.clock_offset_s,
    )


@pytest.mark.parametrize("name", list(VALIDATE_CASES))
def test_validate_refuses_with_the_exact_class_and_message(keys: _Keys, name: str) -> None:
    """Red proof: red_proofs.toml#oidc-validate-lifetime-after-tenant,
    red_proofs.toml#oidc-validate-padded-tenant-reworded and
    red_proofs.toml#oidc-validate-subject-binding-after-expiry.
    """
    case = VALIDATE_CASES[name]
    validator = _validator(keys, case)
    exc = _refusal(lambda: validator.validate(case.token(keys)))
    observed = None if exc is None else (type(exc), str(exc))
    assert observed == (case.expected_type, case.expected_message)


def test_a_library_error_outside_invalid_token_is_still_a_refusal(
    keys: _Keys, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PyJWT error that is not an `InvalidTokenError` resolves to a refusal, not an escape.

    Red proof: red_proofs.toml#oidc-validate-broad-catch-removed.
    """

    def raise_key_error(*_args: object, **_kwargs: object) -> dict:
        raise jwt.exceptions.InvalidKeyError("unusable key")

    monkeypatch.setattr(jwt, "decode", raise_key_error)
    validator = _validator(keys, _Case(lambda k: "", TokenRejected, ""))
    exc = _refusal(lambda: validator.validate(_signed(keys.rsa_private)))
    observed = None if exc is None else (type(exc), str(exc))
    assert observed == (TokenRejected, "invalid: token failed validation")


def test_a_valid_token_yields_the_principal_it_names(keys: _Keys) -> None:
    validator = _validator(
        keys,
        _Case(
            lambda k: "",
            TokenRejected,
            "",
            config={"subject_clearance": {"user-1": ("restricted", True)}},
        ),
    )
    expiry = _now() + 300
    principal = validator.validate(_signed(keys.rsa_private, exp=expiry))
    assert (
        principal.name,
        principal.tenant,
        principal.scopes,
        int(principal.expires_at.timestamp()),
        principal.clearance,
        principal.egress_allowed,
    ) == ("user-1", "acme", frozenset({"recall:read"}), expiry, "restricted", True)


CONFIG_CASES: dict[str, tuple[dict[str, Any], str]] = {
    "blank issuer": ({"issuer": "  "}, "issuer and audience are required"),
    "blank audience": ({"audience": ""}, "issuer and audience are required"),
    "plain http issuer, shown after its trailing slash is stripped": (
        {"issuer": "http://idp.example.com/"},
        "issuer must be an https:// URL, got 'http://idp.example.com'. Identity endpoints are "
        "fetched over https only, so any other scheme refuses every token at request time while "
        "the server boots looking healthy.",
    ),
    "empty algorithm allowlist": (
        {"algorithms": ()},
        "algorithms must not be empty: an allowlist that permits nothing rejects every token, "
        "which is an outage rather than a policy",
    ),
    "symmetric algorithm, diagnosed before the unknown one": (
        {"algorithms": ("RS256", "HS256", "rs512", "none")},
        "refusing symmetric or unsigned algorithms in an OIDC allowlist: ['HS256', 'none']. With "
        "a published verification key an HMAC algorithm IS the algorithm-confusion attack, "
        "because the key an attacker needs to forge with is public.",
    ),
    "unknown algorithm": (
        {"algorithms": ("rs256", "EdDSA")},
        "algorithms names ['EdDSA', 'rs256'], which this server cannot verify: its JWKS loader "
        "serves RSA and EC keys only. Accepted: RS256, RS384, RS512, ES256, ES384, PS256, PS384, "
        "PS512.",
    ),
    "zero refresh interval": (
        {"jwks_refresh_s": 0},
        "jwks_refresh_s must be positive; 0 refetches on every request",
    ),
    "negative clock skew": (
        {"clock_skew_s": -1},
        "clock_skew_s must be >= 0; a negative skew narrows validity",
    ),
    "stale window shorter than the refresh": (
        {"max_stale_key_s": 10, "jwks_refresh_s": 20},
        "max_stale_key_s must be >= jwks_refresh_s",
    ),
    "zero token lifetime": (
        {"max_token_lifetime_s": 0},
        "max_token_lifetime_s must be positive when configured",
    ),
    "blank tenant claim": (
        {"tenant_claim": " "},
        "tenant_claim and scope_claim must be non-empty",
    ),
    "blank scope claim": (
        {"scope_claim": ""},
        "tenant_claim and scope_claim must be non-empty",
    ),
    "allowed tenants as one string": (
        {"allowed_tenants": "acme"},
        "allowed_tenants must be a collection of tenant ids, not a single string (a string would "
        "be split into its characters)",
    ),
    "empty allowed tenants": (
        {"allowed_tenants": []},
        "allowed_tenants must not be empty: an allowlist that permits no tenant rejects every "
        "token, which is an outage rather than a policy. Leave it None to accept any tenant the "
        "IdP asserts.",
    ),
    "padded allowed tenant": (
        {"allowed_tenants": [" acme", "globex", ""]},
        "allowed_tenants entries are empty or padded and could never match a tenant claim: "
        "['', ' acme']",
    ),
    "subject tenants that are not a mapping": (
        {"subject_tenants": [("user-1", {"acme"})]},
        "subject_tenants must be a mapping of sub -> tenants",
    ),
    "empty subject tenants": (
        {"subject_tenants": {}},
        "subject_tenants must not be empty: a binding that names no subject refuses every token. "
        "Leave it None to trust the tenant claim instead.",
    ),
    "subject bound to one string, checked before its key": (
        {"subject_tenants": {" user-1": "acme"}},
        "subject_tenants[' user-1'] must be a collection of tenant ids, not a single string (a "
        "string would be split into its characters)",
    ),
    "padded subject key": (
        {"subject_tenants": {" user-1": {"acme"}}},
        "subject_tenants key ' user-1' is empty, padded or not a string, so it could never match "
        "a `sub` claim",
    ),
    "subject key checked for every subject before any tenant set": (
        {"subject_tenants": {"user-1": set(), 7: {"acme"}}},
        "subject_tenants key 7 is empty, padded or not a string, so it could never match a `sub` "
        "claim",
    ),
    "subject bound to no tenant": (
        {"subject_tenants": {"user-1": set()}},
        "subject_tenants['user-1'] names no tenant",
    ),
    "subject bound to a non-string tenant, checked before padding": (
        {"subject_tenants": {"user-1": {1, " acme"}}},
        "subject_tenants['user-1'] names non-string tenant(s) ['1']",
    ),
    "subject bound to a padded tenant": (
        {"subject_tenants": {"user-1": {" acme"}}},
        "subject_tenants['user-1'] names [' acme'], which is empty or padded and could never "
        "match a tenant claim",
    ),
    "subject bound outside the allowlist": (
        {"allowed_tenants": {"acme"}, "subject_tenants": {"user-1": {"globex", "acme"}}},
        "subject_tenants['user-1'] names ['globex'], which is not in allowed_tenants; that "
        "subject could never reach it",
    ),
    "empty subject clearance": (
        {"subject_clearance": {}},
        "subject_clearance must be a non-empty mapping of sub -> clearance",
    ),
    "subject clearance that is not a mapping": (
        {"subject_clearance": [("user-1", ("internal", False))]},
        "subject_clearance must be a non-empty mapping of sub -> clearance",
    ),
    "padded clearance subject": (
        {"subject_clearance": {"user-1 ": ("internal", False)}},
        "subject_clearance key 'user-1 ' is empty, padded or not a string",
    ),
    "unknown clearance": (
        {"subject_clearance": {"user-1": ("secret", False)}},
        "subject_clearance['user-1'] must be (clearance, egress_allowed) with a clearance in "
        "['confidential', 'internal', 'public', 'restricted']",
    ),
    "egress flag that is not a bool": (
        {"subject_clearance": {"user-1": ("internal", 1)}},
        "subject_clearance['user-1'] must be (clearance, egress_allowed) with a clearance in "
        "['confidential', 'internal', 'public', 'restricted']",
    ),
    "issuer answers before everything else": (
        {"issuer": "", "algorithms": (), "jwks_refresh_s": 0, "allowed_tenants": "acme"},
        "issuer and audience are required",
    ),
    "algorithms answer before the timings": (
        {"algorithms": (), "jwks_refresh_s": 0},
        "algorithms must not be empty: an allowlist that permits nothing rejects every token, "
        "which is an outage rather than a policy",
    ),
    "timings answer before the claim names": (
        {"clock_skew_s": -1, "tenant_claim": ""},
        "clock_skew_s must be >= 0; a negative skew narrows validity",
    ),
    "claim names answer before the tenant allowlist": (
        {"scope_claim": "", "allowed_tenants": "acme"},
        "tenant_claim and scope_claim must be non-empty",
    ),
    "tenant allowlist answers before the subject binding": (
        {"allowed_tenants": [], "subject_tenants": {}},
        "allowed_tenants must not be empty: an allowlist that permits no tenant rejects every "
        "token, which is an outage rather than a policy. Leave it None to accept any tenant the "
        "IdP asserts.",
    ),
    "subject binding answers before the clearance": (
        {"subject_tenants": {}, "subject_clearance": {}},
        "subject_tenants must not be empty: a binding that names no subject refuses every token. "
        "Leave it None to trust the tenant claim instead.",
    ),
}


@pytest.mark.parametrize("name", list(CONFIG_CASES))
def test_config_refuses_with_the_exact_message(name: str) -> None:
    """Red proof: red_proofs.toml#oidc-config-claim-names-after-tenants,
    red_proofs.toml#oidc-config-clearance-egress-unchecked and
    red_proofs.toml#oidc-config-subject-values-before-keys.
    """
    overrides, expected = CONFIG_CASES[name]
    kwargs: dict[str, Any] = {"issuer": ISSUER, "audience": AUDIENCE, **overrides}
    exc = _refusal(lambda: OidcConfig(**kwargs))
    observed = None if exc is None else (type(exc), str(exc))
    assert observed == (ValueError, expected)


def test_config_normalises_what_it_accepts() -> None:
    cfg = OidcConfig(
        issuer="  https://idp.example.com/ ",
        audience=AUDIENCE,
        algorithms=["RS256"],
        allowed_tenants=["acme", "globex"],
        subject_tenants={"user-1": ["acme"]},
        subject_clearance={"user-1": ("public", False)},
    )
    assert (
        cfg.issuer,
        cfg.algorithms,
        cfg.allowed_tenants,
        type(cfg.subject_tenants),
        dict(cfg.subject_tenants or {}),
        type(cfg.subject_clearance),
        dict(cfg.subject_clearance or {}),
    ) == (
        "https://idp.example.com",
        ("RS256",),
        frozenset({"acme", "globex"}),
        MappingProxyType,
        {"user-1": frozenset({"acme"})},
        MappingProxyType,
        {"user-1": ("public", False)},
    )
