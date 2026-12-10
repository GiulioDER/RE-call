"""External OIDC identity: discovery, JWKS, and fail-closed JWT validation.

Why this exists alongside `auth.py`
-----------------------------------
`auth.py` holds STATIC bearer tokens: a shared secret with no expiry and no issuer, valid until
somebody notices and edits a file. This module takes identity from an external provider instead,
so revocation, rotation and expiry belong to the IdP.

Rejections are a taxonomy, not a boolean
----------------------------------------
Every refusal carries a stable `reason`, and the reasons are the API: alerting on `bad_signature`
versus `unknown_kid` watches two different events (a forgery attempt versus a rotation this
process has not caught up with).

Two exception types, on purpose. `TokenRejected` states a fact about the TOKEN (a 401).
`IdentityProviderUnavailable` states a fact about the IdP (a 503). That 401/503 distinction is
this validator's contract to its callers. Through the MCP SDK's `TokenVerifier` boundary both
become a 401, because `verify_token` can only return a token or None; the cause is kept in the
log instead (see `OidcTokenVerifier` in `server_auth.py`), so an operator can still tell an
outage from a forgery wave.

The rejections that carry the most weight
-----------------------------------------------
(Unnumbered on purpose: a hand-maintained count is a thing that goes stale the first time a reason
is added, and one was.)

- **`algorithm_not_allowed`** is checked before any key lookup, and the pinned algorithm — not the
  whole allowlist — is what reaches `jwt.decode`. Membership in the allowlist is not agreement
  with the selected key's family: with a mixed RSA/EC allowlist, `alg: ES256` against an RSA `kid`
  otherwise reaches `ECAlgorithm.prepare_key(RSAPublicKey)` and raises a bare `TypeError` that is
  not a `jwt.InvalidTokenError` and escapes every handler.
- **`missing_kid`** is enforced. Trying every key turns rotation into a signature oracle.
- **`missing_expiry`** because a token with no `exp` never stops being valid.
- **`missing_tenant`** because tenant identity is the isolation boundary, and an empty tenant is
  not "all tenants" — it must never reach the store, where an empty GUC reads as "match nothing".
- **`tenant_not_allowed`** for a genuine token naming a tenant this deployment never provisioned.
  Checked AFTER signature verification: ahead of it, the difference between that and
  `bad_signature` would enumerate the tenant list to a caller holding no credential.
- **`malformed_expiry`** because PyJWT's expiry check passes any far-future value, so an `exp` in
  milliseconds is a valid signature over an unrepresentable instant.
- **`subject_tenant_mismatch`** (with `subject_not_bound` and `missing_subject`) when a
  subject-to-tenant binding is configured. The allowlist above bounds WHICH tenants exist; this
  bounds WHO may name one, and it is the only thing standing between a genuine token from another
  subject of the same IdP and a cross-tenant read. Checked after the signature, for the same
  enumeration reason as `tenant_not_allowed`.

The JWKS cache
--------------
Refreshed every `jwks_refresh_s`. If the IdP is unreachable the cached keys keep working up to
`max_stale_key_s`, then validation fails closed: an IdP blip must not take the fleet down, and a
withdrawn key must stop working in bounded time.

Two properties that are easy to state and easy to get wrong, so both are pinned by test:

1. **A failed fetch never updates `fetched_at`.** Otherwise each failure renews the stale window
   and a withdrawn key works forever — a validator that never fails closed passes a suite whose
   tests only ever fail once.
2. **A forced refresh is bounded per PROCESS, not per call.** An unknown `kid` triggers an
   out-of-band refresh so rotation is picked up without waiting the interval, but bounding that
   per call bounds nothing an attacker controls: N requests with N random kids would be N fetches.

Network IO happens OUTSIDE the cache lock (single-flight), so a slow IdP cannot serialise every
request in the process behind one HTTP call.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import jwt
from jwt.algorithms import RSAAlgorithm

from recall._env import truthy
from recall.errors import RecallError
from recall.observability import get_logger
from recall_mcp.auth import ALL_SCOPES, CLEARANCE_LEVELS, AuthConfigError, Principal

from .oidc_config import (
    DEFAULT_ALGORITHMS as DEFAULT_ALGORITHMS,
    DEFAULT_CLOCK_SKEW_S as DEFAULT_CLOCK_SKEW_S,
    DEFAULT_JWKS_REFRESH_S as DEFAULT_JWKS_REFRESH_S,
    DEFAULT_MAX_STALE_KEY_S as DEFAULT_MAX_STALE_KEY_S,
    OidcConfig as OidcConfig,
)

_log = get_logger("mcp.oidc")


#: Which JWK key types can serve which algorithm family. Selection is checked against this at key
#: load time, so a family mismatch is a clean rejection rather than a library TypeError.
_ALG_KTY = {"RS": "RSA", "PS": "RSA", "ES": "EC"}

_HTTP_TIMEOUT_S = 10
#: Ceiling on an identity endpoint's response body. A timeout bounds how LONG a fetch runs; it does
#: not bound how MUCH arrives, and `response.read()` with no argument reads to EOF. A provider that
#: is compromised, misconfigured, or simply serving an error page from a CDN can therefore hand
#: this process an unbounded body, and the read happens before anything validates a single byte of
#: it. Both fetches here are small and known: an OIDC discovery document is a few kilobytes, and a
#: JWKS carrying even a dozen keys is well under one hundred. 1 MiB is roughly two orders of
#: magnitude of headroom over the largest plausible legitimate response, which is the right shape
#: for a backstop — it should never fire in normal operation, and a provider that trips it is
#: telling you something is wrong rather than being throttled.
_HTTP_MAX_BYTES = 1024 * 1024
#: Floor between forced (unknown-kid) refreshes, as a fraction of the refresh interval.
_FORCED_REFRESH_DIVISOR = 10


class TokenRejected(RecallError):
    """A token was refused. `reason` is a stable slug; the message never contains the token."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


class IdentityProviderUnavailable(TokenRejected):
    """The IdP could not be consulted. A 503, not a 401, in this validator's contract.

    Through the MCP SDK's `TokenVerifier` boundary it still becomes a 401, with the cause kept
    in the log (see `OidcTokenVerifier`). Subclasses `TokenRejected` so an existing caller that catches only that still fails closed;
    a caller that wants the distinction catches this first.
    """


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects outright on identity endpoints.

    `urlopen` follows 30x by default and its handler permits an https -> http downgrade, so a
    scheme check on the URL we were handed says nothing about the URL actually fetched. Key
    material is not something to retrieve over a connection we did not verify.

    The refused 30x response is closed before raising. urllib closes it only on the path where
    this method RETURNS a request to follow; raising skips that, and the socket would otherwise
    stay open until the response object happened to be collected.
    """

    def redirect_request(
        self,
        req: Any,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        _newurl: str,
    ) -> None:
        fp.close()
        raise IdentityProviderUnavailable(
            "discovery_failed", f"identity endpoint attempted a {code} redirect"
        )


_OPENER = urllib.request.build_opener(_NoRedirect)


def _http_get(url: str) -> bytes:
    if not url.startswith("https://"):
        raise IdentityProviderUnavailable(
            "discovery_failed", "refusing a non-https identity endpoint"
        )
    try:
        with _OPENER.open(url, timeout=_HTTP_TIMEOUT_S) as response:
            # One byte PAST the cap, so "arrived at exactly the limit" and "was truncated" are
            # distinguishable. Reading the cap exactly cannot tell a body that just fits from one
            # that was cut off, and silently accepting a truncated JWKS is worse than refusing it:
            # the JSON would fail to parse somewhere unhelpful, or worse, parse into a key set
            # missing the kid this token needs and be cached as authoritative.
            body = response.read(_HTTP_MAX_BYTES + 1)
        if len(body) > _HTTP_MAX_BYTES:
            raise IdentityProviderUnavailable(
                "jwks_unavailable",
                f"identity endpoint returned more than {_HTTP_MAX_BYTES} bytes",
            )
        return bytes(body)
    except urllib.error.HTTPError as exc:
        # HTTPError IS the response object and owns the socket; the `with` above never ran.
        exc.close()
        raise IdentityProviderUnavailable("jwks_unavailable", f"identity endpoint {exc.code}") from exc


def discover_jwks_uri(issuer: str, *, opener: Callable[[str], bytes] | None = None) -> str:
    """Resolve the JWKS URI from the issuer's OIDC discovery document.

    The returned URI is constrained to the issuer's own origin. Without that, a hostile or
    compromised discovery document points this server's fetch at an internal address (a cloud
    metadata endpoint, an admin port) and thereby chooses the key set that verifies every token —
    which makes it a token-forgery path, not merely an information leak.
    """
    fetch = opener or _http_get
    url = issuer.rstrip("/") + "/.well-known/openid-configuration"
    try:
        doc = json.loads(fetch(url))
    except IdentityProviderUnavailable:
        raise
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise IdentityProviderUnavailable("discovery_failed", "discovery document unreadable") from exc
    if not isinstance(doc, dict):
        raise IdentityProviderUnavailable("discovery_failed", "discovery document is not an object")
    if str(doc.get("issuer", "")).rstrip("/") != issuer.rstrip("/"):
        raise IdentityProviderUnavailable(
            "discovery_failed", "discovery issuer does not match configuration"
        )
    uri = doc.get("jwks_uri")
    if not isinstance(uri, str) or not uri.startswith("https://"):
        raise IdentityProviderUnavailable("discovery_failed", "jwks_uri missing or not https")
    if urllib.parse.urlparse(uri).netloc != urllib.parse.urlparse(issuer).netloc:
        raise IdentityProviderUnavailable(
            "discovery_failed", "jwks_uri is not on the issuer's origin"
        )
    return uri


@dataclass
class _CachedKeys:
    keys: dict[str, Any] = field(default_factory=dict)
    fetched_at: float = 0.0
    ever_fetched: bool = False


def _usable_keys(document: Any) -> dict[str, Any]:
    """Parse a JWKS into kid -> key, refusing anything ambiguous.

    Three refusals worth naming, because each one is silent if you skip it:

    - A **duplicate `kid`** is rejected outright rather than last-one-wins. An IdP publishing two
      keys under one id is a rotation bug or an attack; overwriting means the real key stops
      verifying and the other one starts, with nothing logged.
    - A key marked for **encryption** (`use: enc`, or `key_ops` without `verify`) is skipped. It
      was not published to verify signatures, and accepting it widens the trusted set for free.
    - A **family mismatch** is caught here rather than inside PyJWT, where it surfaces as a
      `TypeError` that is not an `InvalidTokenError`.
    """
    if not isinstance(document, dict):
        raise IdentityProviderUnavailable("jwks_unavailable", "JWKS document is not an object")
    entries = document.get("keys")
    if not isinstance(entries, list):
        raise IdentityProviderUnavailable("jwks_unavailable", "JWKS 'keys' is not a list")

    keys: dict[str, Any] = {}
    dropped = 0
    for entry in entries:
        if not isinstance(entry, dict):
            dropped += 1
            continue
        kid = entry.get("kid")
        if not isinstance(kid, str) or not kid:
            dropped += 1  # a key we cannot name cannot be selected by `kid`
            continue
        use = entry.get("use")
        ops = entry.get("key_ops")
        if (use is not None and use != "sig") or (
            isinstance(ops, list) and "verify" not in ops
        ):
            dropped += 1
            continue
        if kid in keys:
            raise IdentityProviderUnavailable(
                "jwks_unavailable", "JWKS publishes two keys under one key id"
            )
        kty = entry.get("kty")
        try:
            if kty == "RSA":
                keys[kid] = RSAAlgorithm.from_jwk(json.dumps(entry))
            elif kty == "EC":
                from jwt.algorithms import ECAlgorithm

                keys[kid] = ECAlgorithm.from_jwk(json.dumps(entry))
            else:
                dropped += 1
        except Exception:  # BROAD-CATCH: fail-open
            # Logged rather than silently swallowed: an unparseable published key otherwise
            # reaches the operator as `unknown_kid`, which says "rotation" when the truth is
            # "the IdP served something we cannot read".
            dropped += 1
            _log.warning("dropping unparseable JWKS entry", extra={"kid_len": len(kid)})
    if dropped:
        _log.warning("dropped %d unusable JWKS entries", dropped)
    if entries and not keys:
        raise IdentityProviderUnavailable("jwks_unavailable", "no usable keys in JWKS")
    return keys


def _kty_for(alg: str) -> str | None:
    return _ALG_KTY.get(alg[:2].upper())


class OidcValidator:
    """Validates a bearer JWT and returns a `Principal`. Tenant comes from the token, only.

    `validate` deliberately takes no tenant argument. With one, some call site would eventually
    pass a request parameter and the isolation model would be decided there.
    """

    def __init__(
        self,
        config: OidcConfig,
        *,
        jwks_uri: str | None = None,
        _jwks_fetcher: Callable[[], dict] | None = None,
        _clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._jwks_uri = jwks_uri
        self._fetcher = _jwks_fetcher
        # Wall clock, not monotonic: `max_stale_key_s` is a bound on how long a WITHDRAWN key may
        # keep working, which is a fact about the outside world. CLOCK_MONOTONIC does not advance
        # while a machine is suspended, so a snapshot-restored VM would silently extend it.
        self._clock = _clock or time.time
        self._cache = _CachedKeys()
        self._lock = threading.Lock()
        #: Held only while fetching, and never together with `_lock` around IO. Single-flight: one
        #: thread fetches, the rest carry on with what is cached.
        self._fetch_lock = threading.Lock()
        self._last_forced_at = 0.0
        self._missing_kids: set[str] = set()
        #: Bumped under `_lock` on every failed fetch. A cold waiter that wakes to a changed value
        #: shares that failure instead of repeating it, so N callers during an outage cost one
        #: fetch rather than N serial timeouts (BUG-003).
        self._failure_seq = 0
        #: No scheduled refresh before this instant after a failed one while stale keys are still
        #: inside the window (PERF-005). It never moves `fetched_at`, so the stale bound holds.
        self._retry_after = 0.0

    @property
    def config(self) -> OidcConfig:
        return self._config

    def _fetch_jwks(self) -> dict:
        if self._fetcher is not None:
            document = self._fetcher()
        else:
            uri = self._jwks_uri or discover_jwks_uri(self._config.issuer)
            self._jwks_uri = uri
            document = json.loads(_http_get(uri))
        if not isinstance(document, dict):
            raise IdentityProviderUnavailable("jwks_unavailable", "JWKS document is not an object")
        return document

    def _snapshot(self) -> _CachedKeys:
        with self._lock:
            return self._cache

    def _refresh(self, cached: _CachedKeys) -> dict[str, Any]:
        """Fetch and install, OUTSIDE the cache lock. Falls back to stale keys inside the window.

        The lock is taken only to read and to publish. Holding it across the HTTP call would make
        one slow IdP serialise every request in the process, which is the same outage the stale
        window exists to prevent, arriving as latency instead of as errors.
        """
        now = self._clock()
        age = now - cached.fetched_at
        if not self._fetch_lock.acquire(blocking=False):
            if cached.ever_fetched:
                # A negative age is a backward wall-clock step: the keys' real age is unknown, so
                # they are treated as stale rather than as freshly fetched.
                if age < 0 or age > self._config.max_stale_key_s:
                    raise IdentityProviderUnavailable(
                        "jwks_unavailable", "cached keys are stale while refresh is in flight"
                    )
                # Warm: serve what we have rather than queue behind the in-flight fetch. This is
                # the case the non-blocking acquire was written for.
                return cached.keys
            # COLD (BUG-001). `cached.keys` is {} — that is not "what we have", it is nothing, and
            # returning it makes `_keys_for` report `unknown_kid` for a GENUINE token. Every
            # concurrent caller during the first fetch after a restart or a rollout gets a 401
            # that reads as a forgery while the IdP is merely slow. So wait for the fetch that is
            # already in flight. Latent until the verifier moved off the event loop (PERF-001):
            # serialised coroutines never raced, real threads do.
            with self._lock:
                seen_failures = self._failure_seq
            self._fetch_lock.acquire()
            cached = self._snapshot()
            if cached.ever_fetched:
                self._fetch_lock.release()
                return cached.keys
            with self._lock:
                failed_meanwhile = self._failure_seq != seen_failures
            if failed_meanwhile:
                # The fetch we waited for failed. Repeating it would make every queued caller pay
                # a full timeout in turn while holding a worker thread (BUG-003).
                self._fetch_lock.release()
                raise IdentityProviderUnavailable(
                    "jwks_unavailable", "identity provider unreachable and no keys are cached"
                )
            # We hold the lock and nobody failed while we waited, so fetch ourselves; `age` must
            # be recomputed against the cache we just read.
            now = self._clock()
            age = now - cached.fetched_at
        try:
            try:
                keys = _usable_keys(self._fetch_jwks())
            except Exception as exc:  # BROAD-CATCH: fail-closed
                # Every fetch-side failure lands here, including the TokenRejected subclasses this
                # module raises for a malformed document. Routing those around the stale window
                # would mean a JSON error page causes a total outage while an HTML one is survived.
                with self._lock:
                    self._failure_seq += 1
                    self._retry_after = now + self._config.jwks_refresh_s / _FORCED_REFRESH_DIVISOR
                if cached.ever_fetched and 0 <= age <= self._config.max_stale_key_s:
                    _log.warning("serving stale JWKS: identity provider unreachable")
                    return cached.keys
                raise IdentityProviderUnavailable(
                    "jwks_unavailable", "identity provider unreachable and cached keys are stale"
                ) from exc
            with self._lock:
                # `fetched_at` advances ONLY here, on success. Updating it on failure would renew
                # the stale window at every failed attempt, so a withdrawn key would work forever.
                self._cache = _CachedKeys(keys=keys, fetched_at=now, ever_fetched=True)
                self._missing_kids.clear()
                self._retry_after = 0.0
                return keys
        finally:
            self._fetch_lock.release()

    def _keys_for(self, kid: str) -> dict[str, Any]:
        cached = self._snapshot()
        now = self._clock()
        age = now - cached.fetched_at
        # A negative age is a backward wall-clock step. Without `age < 0` here the cache would
        # read as fresh until the clock caught up again, extending the stale-key bound by the
        # size of the step, so it is due now; and backoff applies only to a known, bounded age.
        due = not cached.ever_fetched or age < 0 or age >= self._config.jwks_refresh_s
        if due and cached.ever_fetched and 0 <= age <= self._config.max_stale_key_s:
            with self._lock:
                backing_off = now < self._retry_after
            # A refresh just failed: serve the still-valid stale keys until the retry instant
            # rather than send every request to an unreachable IdP (PERF-005).
            due = not backing_off
        keys = self._refresh(cached) if due else cached.keys
        if kid in keys:
            return keys

        # Unknown kid: refresh out of band so a rotation is picked up without waiting the
        # interval. Bounded PER PROCESS, because bounding it per call bounds nothing an attacker
        # controls — N requests with N random kids would be N fetches against the IdP.
        now = self._clock()
        floor = self._config.jwks_refresh_s / _FORCED_REFRESH_DIVISOR
        with self._lock:
            recently_missing = kid in self._missing_kids
            # `0 <=`: after a backward clock step the last forced refresh is in the "future", and
            # without the bound no forced refresh would run until the clock caught up.
            too_soon = 0 <= now - self._last_forced_at < floor
            if not (recently_missing or too_soon):
                self._last_forced_at = now
                forced = True
            else:
                forced = False
        if not forced:
            return keys
        keys = self._refresh(self._snapshot())
        if kid not in keys:
            with self._lock:
                self._missing_kids.add(kid)
        return keys

    def validate(self, token: str) -> Principal:
        """Return the `Principal` a valid token names.

        Raises `TokenRejected` for a token that is refused, or its subclass
        `IdentityProviderUnavailable` when the IdP cannot be consulted. Nothing else escapes.
        """
        alg, kid = self._admitted_header(token)
        key = self._key_matching(alg, kid)
        claims = self._verified_claims(token, key, alg)
        self._check_authorized_party(claims)
        self._check_token_lifetime(claims)
        raw_tenant = self._admitted_tenant(claims)
        subject = claims.get("sub")
        self._check_subject_binding(subject, raw_tenant)
        expires_at = _representable_expiry(claims)
        return self._principal(claims, subject, raw_tenant, expires_at)

    def _admitted_header(self, token: str) -> tuple[str, str]:
        """The `alg` and `kid` of a token whose header may go on to select a key."""
        if not isinstance(token, str) or not token.strip():
            raise TokenRejected("malformed", "empty bearer token")
        try:
            header = jwt.get_unverified_header(token)
        except Exception as exc:  # BROAD-CATCH: fail-closed
            raise TokenRejected("malformed", "token header is not decodable") from exc

        # BEFORE any key lookup: checking after would mean the token's own header had already
        # influenced which key was chosen.
        alg = header.get("alg")
        if not isinstance(alg, str) or alg not in self._config.algorithms:
            shown = alg if isinstance(alg, str) else type(alg).__name__
            raise TokenRejected("algorithm_not_allowed", f"alg {shown[:16]!r} is not allowed")

        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise TokenRejected("missing_kid", "token header carries no key id")
        return alg, kid

    def _key_matching(self, alg: str, kid: str) -> Any:
        """The published key `kid` names, refused unless it is of `alg`'s family."""
        keys = self._keys_for(kid)
        if kid not in keys:
            raise TokenRejected("unknown_kid", "no published key matches this token's key id")

        key = keys[kid]
        # Membership in the allowlist is not agreement with THIS key's family. Caught here, it is
        # a clean rejection; left to PyJWT it is a TypeError that is not an InvalidTokenError and
        # escapes every handler in `_verified_claims`.
        expected = _kty_for(alg)
        actual = type(key).__name__
        if expected == "RSA" and "RSA" not in actual:
            raise TokenRejected("algorithm_not_allowed", "algorithm does not match the key type")
        if expected == "EC" and "Elliptic" not in actual and "EC" not in actual:
            raise TokenRejected("algorithm_not_allowed", "algorithm does not match the key type")
        return key

    def _verified_claims(self, token: str, key: Any, alg: str) -> dict:
        """The claims of a token whose signature, audience, issuer and validity window verify."""
        cfg = self._config
        try:
            return jwt.decode(
                token,
                key=key,
                # The PINNED algorithm, not the allowlist. The pre-check already reduced it to
                # exactly one, and handing PyJWT the full list lets the header re-select a family.
                algorithms=[alg],
                audience=cfg.audience,
                # Both spellings: the config strips a trailing slash, and some IdPs (Auth0) put
                # one in `iss`; PyJWT compares a str exactly (STAKES-002).
                issuer=(cfg.issuer, cfg.issuer + "/"),
                leeway=cfg.clock_skew_s,
                options={"require": ["exp", "iss", "aud"], "verify_signature": True},
            )
        except jwt.ExpiredSignatureError as exc:
            raise TokenRejected("expired", "token expiry is in the past") from exc
        except jwt.ImmatureSignatureError as exc:
            raise TokenRejected("not_yet_valid", "token is not valid yet") from exc
        except jwt.InvalidAudienceError as exc:
            raise TokenRejected("bad_audience", "audience does not match") from exc
        except jwt.InvalidIssuerError as exc:
            raise TokenRejected("bad_issuer", "issuer does not match") from exc
        except jwt.MissingRequiredClaimError as exc:
            missing = getattr(exc, "claim", "")
            reason = "missing_expiry" if missing == "exp" else "missing_claim"
            raise TokenRejected(reason, f"required claim {missing!r} is absent") from exc
        except jwt.InvalidSignatureError as exc:
            raise TokenRejected("bad_signature", "signature does not verify") from exc
        except jwt.InvalidTokenError as exc:
            raise TokenRejected("invalid", "token failed validation") from exc
        except Exception as exc:  # BROAD-CATCH: fail-closed
            # The contract is that EVERY ambiguity resolves to a TokenRejected. `InvalidKeyError`
            # and `PyJWKError` are not `InvalidTokenError` subclasses, and a library that raises
            # something new in a future version must not turn a 401 into a 500.
            raise TokenRejected("invalid", "token failed validation") from exc

    def _check_token_lifetime(self, claims: dict) -> None:
        """Refuse an `iat` to `exp` span that breaks `max_token_lifetime_s`, when it is set."""
        cfg = self._config
        if cfg.max_token_lifetime_s is None:
            return
        try:
            if "iat" not in claims:
                raise KeyError("iat")
            issued_at = float(claims["iat"])
            expiry = float(claims["exp"])
        except (TypeError, ValueError, KeyError) as exc:
            raise TokenRejected("malformed_expiry", "token lifetime claims are invalid") from exc
        if not math.isfinite(issued_at) or not math.isfinite(expiry) or expiry < issued_at:
            raise TokenRejected("malformed_expiry", "token lifetime claims are invalid")
        if issued_at > self._clock() + cfg.clock_skew_s:
            raise TokenRejected("not_yet_valid", "token issued-at time is in the future")
        if expiry - issued_at > cfg.max_token_lifetime_s:
            raise TokenRejected("token_lifetime_too_long", "token lifetime exceeds deployment policy")

    def _admitted_tenant(self, claims: dict) -> str:
        """The tenant claim, verbatim, once it is present, unpadded and provisioned."""
        cfg = self._config
        raw_tenant = claims.get(cfg.tenant_claim)
        if not isinstance(raw_tenant, str) or not raw_tenant.strip():
            raise TokenRejected(
                "missing_tenant",
                f"claim {cfg.tenant_claim!r} is absent or empty; an empty tenant is not a tenant",
            )
        if raw_tenant != raw_tenant.strip():
            # Rejected, not normalised. `auth.parse_principals` stores tenants verbatim and the
            # registry does exact string membership, so silently trimming here would make one
            # tenant id mean two different things depending on which factory built the Principal.
            raise TokenRejected(
                "malformed_tenant", "tenant claim has leading or trailing whitespace"
            )
        # AFTER the signature, deliberately. Reached before `jwt.decode`, this check would answer
        # "does tenant X exist here?" for a caller holding no credential at all: a forgery naming
        # a provisioned tenant would come back `bad_signature` while one naming an unprovisioned
        # tenant came back `tenant_not_allowed`, and the difference enumerates the deployment.
        if cfg.allowed_tenants is not None and raw_tenant not in cfg.allowed_tenants:
            raise TokenRejected(
                "tenant_not_allowed",
                "the token is genuine, but names a tenant this deployment did not provision",
            )
        return raw_tenant

    def _check_subject_binding(self, subject: object, raw_tenant: str) -> None:
        """Refuse a subject that `subject_tenants`, when it is set, does not bind to the tenant."""
        subject_tenants = self._config.subject_tenants
        if subject_tenants is None:
            return
        # AFTER the signature, for the reason the tenant allowlist is: ahead of it, a forged
        # token would answer "is this a known subject here?" for a caller holding nothing.
        if not isinstance(subject, str) or not subject.strip():
            # `sub` is optional to this validator in general (the principal name falls back to
            # the tenant), but with a binding it is the LOOKUP KEY, and a fallback to the
            # tenant would check the tenant against itself.
            raise TokenRejected(
                "missing_subject",
                "a subject-to-tenant binding is configured, so `sub` is required",
            )
        bound = subject_tenants.get(subject)
        if bound is None:
            raise TokenRejected(
                "subject_not_bound",
                "this subject is not bound to any tenant in this deployment",
            )
        if raw_tenant not in bound:
            # The cross-tenant read the allowlist cannot prevent: the tenant IS provisioned
            # and the token IS genuine; it is simply not this subject's tenant.
            raise TokenRejected(
                "subject_tenant_mismatch",
                "this subject is not bound to the tenant its token names",
            )

    def _principal(
        self, claims: dict, subject: object, raw_tenant: str, expires_at: datetime
    ) -> Principal:
        """The `Principal` of a token that passed every check, with its server-side clearance."""
        cfg = self._config
        clearance, egress_allowed = "internal", False
        if cfg.subject_clearance is not None and isinstance(subject, str):
            # Looked up by the verified `sub`, never read from a claim: see `subject_clearance`.
            clearance, egress_allowed = cfg.subject_clearance.get(subject, ("internal", False))
        return Principal(
            name=str(subject or raw_tenant),
            tenant=raw_tenant,
            scopes=_parse_scope_claim(claims.get(cfg.scope_claim)),
            # Carried onto the Principal, not merely checked here. The Principal is the object
            # that travels; without this a five-minute JWT becomes a credential downstream code
            # believes never expires.
            expires_at=expires_at,
            clearance=clearance,
            egress_allowed=egress_allowed,
        )

    def _check_authorized_party(self, claims: dict) -> None:
        """OIDC Core 3.1.3.7: a multi-audience token must name us in `azp`.

        Without it, any other client of the same IdP that can obtain a token listing our audience
        is a valid caller here — and the `tenant` claim it carries becomes our isolation boundary.
        """
        if not self._config.require_azp_for_multi_audience:
            return
        aud = claims.get("aud")
        if isinstance(aud, (list, tuple)) and len(aud) > 1:
            if claims.get("azp") != self._config.audience:
                raise TokenRejected(
                    "bad_audience",
                    "multi-audience token is not authorised to this party",
                )


def _representable_expiry(claims: dict) -> datetime:
    """`exp` as an aware datetime, refused when it is not a representable epoch second."""
    try:
        return datetime.fromtimestamp(int(claims["exp"]), tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        # PyJWT's own expiry check is `exp <= now - leeway`, which any far-future value sails
        # through. So an IdP emitting `exp` in MILLISECONDS yields a correctly signed token
        # whose expiry is ~1.8e12 and not representable as a datetime. OSError and
        # OverflowError are not InvalidTokenError, so this escaped every handler in
        # `OidcValidator._verified_claims` and falsified the contract stated at the top of this
        # module: EVERY ambiguity resolves to a TokenRejected. It reached the caller as a 500 on
        # a genuine token.
        raise TokenRejected(
            "malformed_expiry",
            "exp is not a representable epoch-second value (milliseconds, perhaps?)",
        ) from exc


def _parse_scope_claim(raw: object) -> frozenset[str]:
    """Accept the space-delimited string of RFC 8693 or a JSON list; ignore unknown scopes.

    Unknown scopes are dropped rather than rejected, unlike the static-token file. The file is OUR
    configuration, so a typo there is an operator error worth failing on; the token comes from an
    IdP that legitimately issues scopes for other audiences. The filter is an allowlist
    intersection, so the failure direction is always LESS privilege.
    """
    if isinstance(raw, str):
        candidates = raw.split()
    elif isinstance(raw, (list, tuple)):
        candidates = [str(item) for item in raw]
    else:
        candidates = []
    return frozenset(scope for scope in candidates if scope in ALL_SCOPES)


#: Env keys. Named here so `build_auth` and the error messages cannot drift apart.
ENV_ISSUER = "RECALL_OIDC_ISSUER"
ENV_AUDIENCE = "RECALL_OIDC_AUDIENCE"
ENV_TENANTS = "RECALL_OIDC_TENANTS"
ENV_ALGORITHMS = "RECALL_OIDC_ALGORITHMS"
ENV_SUBJECT_TENANTS = "RECALL_OIDC_SUBJECT_TENANTS"
ENV_SUBJECT_CLEARANCE = "RECALL_OIDC_SUBJECT_CLEARANCE"
ENV_TRUST_TENANT_CLAIM = "RECALL_OIDC_TRUST_TENANT_CLAIM"
ENV_JWKS_REFRESH_SECONDS = "RECALL_OIDC_JWKS_REFRESH_SECONDS"
ENV_MAX_LIFETIME_SECONDS = "RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS"

def oidc_non_issuer_env_keys() -> tuple[str, ...]:
    """Every OIDC env key EXCEPT the issuer, which is the one that switches the mechanism on.

    DERIVED, not hand-listed. The hand-written tuple this replaces named three keys, and the two
    added with the subject binding were not among them, so pinning a subject map and mistyping the
    issuer booted on static tokens with a complete-looking OIDC block. An enumeration that must be
    remembered is one that will be forgotten.

    Two things the first attempt at this got wrong, both found by mutation:

    - It filtered on the NAME prefix `ENV_` and not on the VALUE. Importing `auth.ENV_TOKENS_FILE`
      into this module — one plausible line, and `server_auth.py` already imports that alias — would
      have added `RECALL_AUTH_TOKENS_FILE` to the list and refused **every static deployment** as
      a partial OIDC block. The value predicate is the load-bearing one.
    - It was a module-level constant, so it saw only the constants defined ABOVE it. That replaced
      a remembered enumeration with a remembered definition ORDER, which nothing enforced. A
      function reads the module's globals when called, so a constant added anywhere is included.
    """
    return tuple(
        sorted(
            value
            for name, value in list(globals().items())
            if name.startswith("ENV_")
            and isinstance(value, str)
            and value.startswith("RECALL_OIDC_")
            and value != ENV_ISSUER
        )
    )


def _csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_subject_tenants(raw: str) -> dict[str, frozenset[str]] | None:
    """`sub:tenant,sub:tenant,...` into a mapping, or None when unset.

    A subject may appear more than once; the tenants accumulate, because one service account
    legitimately serves several tenants. A malformed PAIR refuses rather than being skipped: a
    skipped pair is a subject that silently cannot authenticate, or worse, one whose absence from
    the map is read as "not bound" and refuses at request time for a reason naming nothing. Empty
    list items are tolerated, so a trailing comma is not a boot failure.
    """
    if not raw:
        return None
    mapping: dict[str, set[str]] = {}
    for entry in _csv(raw):
        # Split on the LAST colon. A `sub` legitimately contains colons — Kubernetes issues
        # `system:serviceaccount:ns:sa`, and URN- and URL-shaped subjects are common — while a
        # tenant id is ours and is required not to. Splitting on the FIRST colon made every such
        # subject unconfigurable, which pushed exactly those deployments onto the trust flag: the
        # unsafe path this feature exists to replace.
        #
        # The trade is real and worth stating: the tenant is the LAST segment, so a subject that
        # contains colons and whose tenant was FORGOTTEN parses as a shorter subject bound to the
        # wrong tenant rather than as an error. What catches that is not this parser but the
        # cross-check against `allowed_tenants` in `OidcConfig`, which refuses a binding naming a
        # tenant this deployment never provisioned. A one-colon entry stays inherently ambiguous
        # under either split; that is not fixable by choosing a side.
        subject, separator, tenant = entry.rpartition(":")
        if subject.strip().endswith(":"):
            # `a::b`. Whatever was meant, the subject is not `a:`, and a trailing colon can never
            # match a `sub` either.
            raise AuthConfigError(
                f"{ENV_SUBJECT_TENANTS} entry {entry!r} leaves a trailing colon on the subject; "
                f"remove the doubled separator"
            )
        if not separator or not subject.strip() or not tenant.strip():
            raise AuthConfigError(
                f"{ENV_SUBJECT_TENANTS} entry {entry!r} is malformed; expected `sub:tenant` "
                f"pairs separated by commas, e.g. alice@corp:acme,svc-etl:globex. The tenant is "
                f"everything after the LAST colon, so a subject may itself contain colons "
                f"(system:serviceaccount:ns:sa:my-tenant binds that service account to my-tenant)."
            )
        mapping.setdefault(subject.strip(), set()).add(tenant.strip())
    if not mapping:
        raise AuthConfigError(f"{ENV_SUBJECT_TENANTS} is set but names no subject")
    return {s: frozenset(t) for s, t in mapping.items()}


def _parse_subject_clearance(raw: str) -> dict[str, tuple[str, bool]] | None:
    """`sub:clearance[+egress],...` into a mapping, or None when unset.

    Split on the LAST colon, as `RECALL_OIDC_SUBJECT_TENANTS` is, so a subject may contain
    colons. A malformed entry or an unknown clearance refuses: a skipped entry would leave that
    subject silently at the default, and a typo in a clearance would read as `internal`. A subject
    named twice refuses too, because two grants for one subject have no safe merge.
    """
    if not raw:
        return None
    mapping: dict[str, tuple[str, bool]] = {}
    for entry in _csv(raw):
        subject, separator, grant = entry.rpartition(":")
        subject, grant = subject.strip(), grant.strip()
        level, plus, flag = grant.partition("+")
        if not separator or not subject or subject.endswith(":") or level not in CLEARANCE_LEVELS:
            raise AuthConfigError(
                f"{ENV_SUBJECT_CLEARANCE} entry {entry!r} is malformed; expected `sub:clearance` "
                f"or `sub:clearance+egress` pairs separated by commas, with a clearance in "
                f"{sorted(CLEARANCE_LEVELS)}, e.g. alice@corp:confidential,svc-etl:internal+egress"
            )
        if plus and flag != "egress":
            raise AuthConfigError(
                f"{ENV_SUBJECT_CLEARANCE} entry {entry!r}: the only suffix is `+egress`"
            )
        if subject in mapping:
            raise AuthConfigError(f"{ENV_SUBJECT_CLEARANCE} names {subject!r} more than once")
        mapping[subject] = (level, bool(plus))
    if not mapping:
        raise AuthConfigError(f"{ENV_SUBJECT_CLEARANCE} is set but names no subject")
    return mapping


def oidc_env_present(env: dict[str, str] | None = None) -> bool:
    """Whether an OIDC block is configured, refusing a PARTIAL one.

    Separate from `oidc_validator_from_env` because presence has to be decided before the caller
    knows whether it will build a validator, and this check must not depend on that decision.
    Gating it behind "are we building OIDC?" is how it silently stopped running once `build_auth`
    learned to select a mechanism: the issuer is the only key that switches OIDC on, so a
    misspelling of THAT key made the whole block invisible, including this guard.
    """
    source = dict(os.environ) if env is None else env
    if source.get(ENV_ISSUER, "").strip():
        return True
    # A partially-configured block is refused rather than ignored (DEPLOY-001). Misspelling the
    # issuer while the others are correct otherwise boots the server on static tokens with a
    # complete-looking OIDC block in its environment, doing nothing. The misspelling is actively
    # invited by the neighbouring RECALL_AUTH_ISSUER_URL.
    stray = sorted(k for k in oidc_non_issuer_env_keys() if source.get(k, "").strip())
    if stray:
        raise AuthConfigError(
            f"{', '.join(stray)} set without {ENV_ISSUER}. OIDC is switched on by {ENV_ISSUER} "
            f"alone, so this configuration authenticates nobody through the provider while "
            f"appearing to. Set {ENV_ISSUER} (check the spelling: it is not "
            f"RECALL_AUTH_ISSUER_URL, which is the metadata issuer), or unset the rest."
        )
    return False


def _oidc_tenants(source: dict[str, str]) -> frozenset[str]:
    """The provisioned tenants of `RECALL_OIDC_TENANTS`, which OIDC requires."""
    raw_tenants = source.get(ENV_TENANTS, "").strip()
    if not raw_tenants:
        raise AuthConfigError(
            f"{ENV_TENANTS} is required with {ENV_ISSUER}: a comma-separated list of the tenants "
            f"this deployment serves. Absent is not 'every tenant' — the IdP vouches for identity "
            f"and knows nothing about this deployment's topology, so without the list any tenant "
            f"claim it signs would open a store no operator provisioned."
        )
    return frozenset(_csv(raw_tenants))


def _oidc_algorithms(source: dict[str, str]) -> tuple[str, ...]:
    """The configured signing algorithm allowlist, or the defaults when it is unset."""
    raw_algorithms = source.get(ENV_ALGORITHMS, "").strip()
    if raw_algorithms:
        # Present-but-unparseable is refused rather than falling back (SEC-006, ENV-003). A bare
        # `or DEFAULT_ALGORITHMS` cannot tell "unset" from "set to something meaningless", so an
        # operator NARROWING the allowlist and mistyping it silently got the WIDEST one. An entry
        # outside the serviceable set (`EdDSA`, a typo) is refused by `OidcConfig` itself, and the
        # ValueError rewrap below turns that into an AuthConfigError.
        algorithms = tuple(a.upper() for a in _csv(raw_algorithms))
        if not algorithms:
            raise AuthConfigError(
                f"{ENV_ALGORITHMS} is set but names no algorithm. Unset it to accept the "
                f"defaults ({', '.join(DEFAULT_ALGORITHMS)}); an empty list rejects every token."
            )
    else:
        algorithms = DEFAULT_ALGORITHMS
    return algorithms


def _require_tenant_binding(
    subject_tenants: dict[str, frozenset[str]] | None,
    trusts_claim: bool,
    issuer: str,
    audience: str,
) -> None:
    """Refuse unless exactly one of the subject mapping and the trusted tenant claim is set."""
    if subject_tenants is not None and trusts_claim:
        raise AuthConfigError(
            f"{ENV_SUBJECT_TENANTS} and {ENV_TRUST_TENANT_CLAIM} are both set, and they answer "
            f"the same question differently: one pins which tenants a subject may name, the other "
            f"declares the IdP authoritative for that. Whichever won, the other would sit in the "
            f"configuration looking effective. Unset one."
        )
    if subject_tenants is None and not trusts_claim:
        # The unsafe path is opt-IN and loud (SEC-004). A tenant allowlist bounds WHICH tenants
        # exist, not WHO may name one, so without a binding any subject holding a token from this
        # issuer reaches any provisioned tenant. That is a legitimate deployment when the IdP
        # derives the claim from an authoritative mapping — but it is a decision, and a warning
        # about it lands in a startup journal nobody reads.
        raise AuthConfigError(
            f"neither {ENV_SUBJECT_TENANTS} nor {ENV_TRUST_TENANT_CLAIM} is set. The tenant "
            f"allowlist bounds WHICH tenants exist, not WHO may name one: without one of these, "
            f"any subject that can obtain a token from {issuer} for audience {audience!r} reaches "
            f"every tenant in {ENV_TENANTS}. Either pin the mapping "
            f"({ENV_SUBJECT_TENANTS}=sub:tenant,...), or set {ENV_TRUST_TENANT_CLAIM}=1 to "
            f"declare that your IdP mints `tenant` from an authoritative subject-to-organisation "
            f"mapping and never from a user-editable attribute."
        )


def _env_positive_int(source: dict[str, str], name: str, default: int) -> int:
    """`name` from `source` as a positive integer, `default` when unset."""
    raw = source.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise AuthConfigError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise AuthConfigError(f"{name} must be a positive integer")
    return value


def _jwks_refresh_seconds(source: dict[str, str]) -> int:
    """The JWKS refresh interval, refused above the stale-key ceiling it could never beat."""
    jwks_refresh_s = _env_positive_int(source, ENV_JWKS_REFRESH_SECONDS, DEFAULT_JWKS_REFRESH_S)
    if jwks_refresh_s > DEFAULT_MAX_STALE_KEY_S:
        # The stale-key window is not configurable from the environment, and it must be at least
        # the refresh interval. Naming the variable here beats OidcConfig's generic message about
        # `max_stale_key_s`, a field the operator never set; widening the window instead would let
        # a withdrawn key keep working for longer.
        raise AuthConfigError(
            f"{ENV_JWKS_REFRESH_SECONDS}={jwks_refresh_s} exceeds the {DEFAULT_MAX_STALE_KEY_S} s "
            f"ceiling: cached keys may be served at most {DEFAULT_MAX_STALE_KEY_S} s after the "
            f"last successful fetch, so a longer refresh interval could never take effect."
        )
    return jwks_refresh_s


def oidc_validator_from_env(env: dict[str, str] | None = None) -> OidcValidator | None:
    """Build a validator from `RECALL_OIDC_*`, or None when the issuer is unset.

    None means "OIDC not configured", exactly as `token_registry_from_env` returns None for "no
    static tokens". Deciding whether that is acceptable belongs to the caller, which knows the
    transport.

    Constructing a validator performs NO network IO. Discovery and the first JWKS fetch happen on
    the first token, so an IdP that is briefly unreachable delays a request rather than preventing
    the server from booting — the same reasoning as the stale-key window, applied to startup.
    """
    source = dict(os.environ) if env is None else env
    if not oidc_env_present(source):
        return None
    issuer = source.get(ENV_ISSUER, "").strip()

    audience = source.get(ENV_AUDIENCE, "").strip()
    if not audience:
        raise AuthConfigError(
            f"{ENV_ISSUER} is set, so {ENV_AUDIENCE} is required. It is the audience this server "
            f"accepts; without it any token the IdP issued for any of its clients would verify "
            f"here, and that token's tenant claim would become this server's isolation boundary."
        )

    tenants = _oidc_tenants(source)
    algorithms = _oidc_algorithms(source)

    subject_tenants = _parse_subject_tenants(source.get(ENV_SUBJECT_TENANTS, "").strip())
    trusts_claim = truthy(source.get(ENV_TRUST_TENANT_CLAIM))
    _require_tenant_binding(subject_tenants, trusts_claim, issuer, audience)

    jwks_refresh_s = _jwks_refresh_seconds(source)

    try:
        config = OidcConfig(
            issuer=issuer,
            audience=audience,
            algorithms=algorithms,
            allowed_tenants=tenants,
            subject_tenants=subject_tenants,
            subject_clearance=_parse_subject_clearance(
                source.get(ENV_SUBJECT_CLEARANCE, "").strip()
            ),
            jwks_refresh_s=jwks_refresh_s,
            # Opt-in: unset applies no lifetime cap, and the schema documents no default.
            max_token_lifetime_s=(
                _env_positive_int(source, ENV_MAX_LIFETIME_SECONDS, 0)
                if source.get(ENV_MAX_LIFETIME_SECONDS)
                else None
            ),
        )
    except ValueError as exc:
        # A ValueError out of a config constructor reads as a bug at the call site. Restated as
        # AuthConfigError it joins the class this server already refuses to boot on.
        raise AuthConfigError(f"invalid RECALL_OIDC_* configuration: {exc}") from exc

    _log.info(
        "OIDC identity configured: issuer=%s audience=%s, %d provisioned tenant(s)",
        issuer,
        audience,
        len(tenants),
    )
    return OidcValidator(config)


__all__ = [
    "DEFAULT_ALGORITHMS",
    "DEFAULT_CLOCK_SKEW_S",
    "DEFAULT_JWKS_REFRESH_S",
    "DEFAULT_MAX_STALE_KEY_S",
    "ENV_ALGORITHMS",
    "ENV_AUDIENCE",
    "ENV_ISSUER",
    "ENV_JWKS_REFRESH_SECONDS",
    "ENV_MAX_LIFETIME_SECONDS",
    "ENV_TENANTS",
    "IdentityProviderUnavailable",
    "OidcConfig",
    "OidcValidator",
    "TokenRejected",
    "ENV_SUBJECT_CLEARANCE",
    "ENV_SUBJECT_TENANTS",
    "ENV_TRUST_TENANT_CLAIM",
    "discover_jwks_uri",
    "oidc_env_present",
    "oidc_non_issuer_env_keys",
    "oidc_validator_from_env",
]
