"""Validated settings for an external OIDC issuer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from urllib.parse import urlsplit

from recall_mcp.auth import CLEARANCE_LEVELS

#: Spec defaults. Named so a caller overriding one is visibly overriding a documented value.
DEFAULT_CLOCK_SKEW_S = 60
DEFAULT_JWKS_REFRESH_S = 15 * 60
DEFAULT_MAX_STALE_KEY_S = 60 * 60

#: Asymmetric only. Including any HS* algorithm alongside a published verification key IS the
#: algorithm-confusion vulnerability, not a configuration preference.
DEFAULT_ALGORITHMS = ("RS256", "RS384", "RS512", "ES256", "ES384", "PS256", "PS384", "PS512")


@dataclass(frozen=True)
class OidcConfig:
    """Validation settings for one OIDC issuer.

    Every field is validated in `__post_init__`; an invalid configuration raises ValueError at
    construction rather than refusing tokens at request time.
    """

    issuer: str
    audience: str
    algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS
    clock_skew_s: int = DEFAULT_CLOCK_SKEW_S
    jwks_refresh_s: int = DEFAULT_JWKS_REFRESH_S
    max_stale_key_s: int = DEFAULT_MAX_STALE_KEY_S
    max_token_lifetime_s: int | None = None
    tenant_claim: str = "tenant"
    scope_claim: str = "scope"
    #: Require `azp` to name us when a token carries several audiences (OIDC Core 3.1.3.7).
    require_azp_for_multi_audience: bool = True
    #: Tenants this deployment provisioned, or None to accept whatever the IdP asserts.
    #:
    #: The IdP vouches for identity; it knows nothing about our topology. A token reading
    #: `tenant: initech` is not forged merely because we never provisioned initech — but admitting
    #: it would open a store for a namespace no operator configured, and `StoreRegistry` is built
    #: on the property that its tenant set comes from configuration and never from traffic.
    #:
    #: None is permissive so the validator remains usable on its own terms; `build_auth` is what
    #: refuses to DEPLOY without one, which is where the decision belongs.
    allowed_tenants: frozenset[str] | None = None
    #: `sub` -> the tenants that subject may name, or None to trust the tenant claim outright.
    #:
    #: The allowlist above bounds WHICH tenants exist. It does not bind WHO may name one, and
    #: those are different questions: with an allowlist alone, any subject able to obtain a token
    #: from the issuer with our audience reaches whichever provisioned tenant its claim names.
    #: Nothing here can verify that an IdP derived that claim from an authoritative mapping rather
    #: than from a user-editable profile attribute, so a deployment that cannot make that promise
    #: pins the mapping here instead.
    #:
    #: None is permissive so the validator stays usable on its own terms, as for `allowed_tenants`.
    #: The decision lives elsewhere than that field's, though: `oidc_validator_from_env` refuses
    #: None unless `RECALL_OIDC_TRUST_TENANT_CLAIM=1` makes trusting the claim an explicit choice,
    #: rather than `build_auth`.
    subject_tenants: Mapping[str, frozenset[str]] | None = None
    #: `sub` -> (clearance, egress_allowed) for the source policy. Server-side for the same reason
    #: as `subject_tenants`: a clearance taken from an IdP claim is only as trustworthy as however
    #: that claim was minted. An unlisted subject keeps the policy default, `internal` and no
    #: egress. None binds nobody.
    subject_clearance: Mapping[str, tuple[str, bool]] | None = None

    def __post_init__(self) -> None:
        self._validate_issuer_and_audience()
        self._validate_algorithms()
        self._validate_intervals()
        if not self.tenant_claim.strip() or not self.scope_claim.strip():
            raise ValueError("tenant_claim and scope_claim must be non-empty")
        if self.allowed_tenants is not None:
            self._validate_allowed_tenants(self.allowed_tenants)
        if self.subject_tenants is not None:
            self._validate_subject_tenant_keys()
            object.__setattr__(
                self,
                "subject_tenants",
                # A read-only view: `allowed_tenants` beside it is a frozenset and cannot be
                # widened in place, and this is the same boundary. A plain dict on a frozen
                # dataclass let `config.subject_tenants[x] = ...` add an unvalidated binding at
                # runtime, bypassing every check above.
                MappingProxyType({s: frozenset(t) for s, t in self.subject_tenants.items()}),
            )
            self._validate_subject_tenant_values(self.subject_tenants)
        if self.subject_clearance is not None:
            self._validate_subject_clearance()
            # Frozen like subject_tenants, so a binding cannot be widened after validation.
            object.__setattr__(
                self, "subject_clearance", MappingProxyType(dict(self.subject_clearance))
            )

    def _validate_issuer_and_audience(self) -> None:
        if not self.issuer.strip() or not self.audience.strip():
            raise ValueError("issuer and audience are required")
        # Normalised ONCE, here, so discovery and `jwt.decode` cannot disagree about what the
        # issuer is (BUG-003). `discover_jwks_uri` rstrips both sides and therefore tolerates a
        # trailing slash, while `jwt.decode(issuer=...)` is an exact string compare against `iss`
        # and does not — so `https://idp.example.com/` used to boot, discover its JWKS
        # successfully, and then refuse every genuine token as `bad_issuer`: a total outage from
        # one trailing character, reported as though the IdP were signing the wrong tokens.
        object.__setattr__(self, "issuer", self.issuer.strip().rstrip("/"))
        issuer = urlsplit(self.issuer)
        if (
            not self.issuer.startswith("https://")
            or not issuer.hostname
            or "?" in self.issuer
            or "#" in self.issuer
        ):
            # Checked HERE, not only where it is fetched (STAKES-003). `_http_get` already refuses
            # a non-https identity endpoint, but that refusal arrives on the FIRST REQUEST and is
            # reported as `jwks_unavailable` — "the provider is unreachable" — which sends an
            # operator hunting a network fault for a value that could never have worked. This is
            # the same reasoning that refuses an un-matchable tenant entry one field below:
            # configuration that cannot succeed should fail at construction, not per request.
            raise ValueError(
                "issuer must be an https:// URL with a host and without a query or fragment"
            )

    def _validate_algorithms(self) -> None:
        object.__setattr__(self, "algorithms", tuple(self.algorithms))
        if not self.algorithms:
            raise ValueError("algorithms must not be empty: an allowlist that permits nothing "
                             "rejects every token, which is an outage rather than a policy")
        weak = [a for a in self.algorithms if a.upper().startswith("HS") or a.lower() == "none"]
        if weak:
            raise ValueError(
                f"refusing symmetric or unsigned algorithms in an OIDC allowlist: {weak}. "
                "With a published verification key an HMAC algorithm IS the algorithm-confusion "
                "attack, because the key an attacker needs to forge with is public."
            )
        # AFTER the weak check, so HS256 keeps its specific diagnosis rather than being reported
        # as merely unrecognised. Checked in the CONFIG and not only in the env factory (BUG-004),
        # so direct construction gets the same treatment: an unrecognised name — a typo, a
        # lower-cased `rs256` compared case-sensitively against the header, or an `EdDSA` for
        # which `_usable_keys` loads no key — otherwise builds a validator that boots healthy and
        # refuses every token as a generic `invalid`, naming nothing an operator can act on.
        unknown = sorted(set(self.algorithms) - set(DEFAULT_ALGORITHMS))
        if unknown:
            raise ValueError(
                f"algorithms names {unknown}, which this server cannot verify: its JWKS loader "
                f"serves RSA and EC keys only. Accepted: {', '.join(DEFAULT_ALGORITHMS)}."
            )

    def _validate_intervals(self) -> None:
        if self.jwks_refresh_s <= 0:
            raise ValueError("jwks_refresh_s must be positive; 0 refetches on every request")
        if self.clock_skew_s < 0:
            raise ValueError("clock_skew_s must be >= 0; a negative skew narrows validity")
        if self.max_stale_key_s < self.jwks_refresh_s:
            raise ValueError("max_stale_key_s must be >= jwks_refresh_s")
        if self.max_token_lifetime_s is not None and self.max_token_lifetime_s <= 0:
            raise ValueError("max_token_lifetime_s must be positive when configured")

    def _validate_allowed_tenants(self, allowed: frozenset[str]) -> None:
        if isinstance(allowed, (str, bytes)):
            # `frozenset("acme")` is {"a","c","e","m"} (BUG-002): the allowlist would refuse
            # the tenant the operator named and admit four one-letter tenants nobody
            # provisioned, passing both checks below because single characters are neither
            # empty nor padded. A string is the single likeliest wrong type here.
            raise ValueError(
                "allowed_tenants must be a collection of tenant ids, not a single string "
                "(a string would be split into its characters)"
            )
        object.__setattr__(self, "allowed_tenants", frozenset(allowed))
        if not self.allowed_tenants:
            raise ValueError(
                "allowed_tenants must not be empty: an allowlist that permits no tenant "
                "rejects every token, which is an outage rather than a policy. Leave it None "
                "to accept any tenant the IdP asserts."
            )
        # `validate` REFUSES a padded tenant claim rather than trimming it, so a padded entry
        # here could never match any token. That tenant would read as provisioned in the
        # configuration and be refused at every single request.
        unmatchable = sorted(t for t in self.allowed_tenants if not t or t != t.strip())
        if unmatchable:
            raise ValueError(
                f"allowed_tenants entries are empty or padded and could never match a "
                f"tenant claim: {unmatchable}"
            )

    def _validate_subject_tenant_keys(self) -> None:
        """The binding's shape and keys, checked before it is frozen into a read-only view."""
        if not isinstance(self.subject_tenants, Mapping):
            # `.items()` on a non-mapping raises AttributeError, which is not the ValueError
            # `oidc_validator_from_env` translates into AuthConfigError, so it would escape
            # the class this module promises for configuration errors.
            #
            # `Mapping`, not `dict`: this class normalises to a MappingProxyType below, so an
            # exact-dict check made OidcConfig reject its OWN output — `dataclasses.replace`,
            # `copy.deepcopy` and constructing one config from another's binding all went from
            # working to raising, with a message saying a mapping was not a mapping.
            raise ValueError("subject_tenants must be a mapping of sub -> tenants")
        if not self.subject_tenants:
            raise ValueError(
                "subject_tenants must not be empty: a binding that names no subject refuses "
                "every token. Leave it None to trust the tenant claim instead."
            )
        for subject, tenants in self.subject_tenants.items():
            # The SAME guards allowed_tenants carries, because this field is the other half of
            # the same isolation boundary and the failure modes are identical.
            if isinstance(tenants, (str, bytes)):
                raise ValueError(
                    f"subject_tenants[{subject!r}] must be a collection of tenant ids, not a "
                    f"single string (a string would be split into its characters)"
                )
            if not isinstance(subject, str) or not subject or subject != subject.strip():
                # `validate` looks the subject up VERBATIM against the `sub` claim, so a key
                # that is empty, padded or not a string can never match: it reads as
                # provisioning while refusing every request.
                raise ValueError(
                    f"subject_tenants key {subject!r} is empty, padded or not a string, so it "
                    f"could never match a `sub` claim"
                )

    def _validate_subject_tenant_values(self, bindings: Mapping[str, frozenset[str]]) -> None:
        """The tenants each subject is bound to, checked on the frozen view."""
        for subject, tenants in bindings.items():
            if not tenants:
                raise ValueError(f"subject_tenants[{subject!r}] names no tenant")
            mistyped = sorted(repr(t) for t in tenants if not isinstance(t, str))
            if mistyped:
                # Checked before `.strip()` below, which would otherwise raise AttributeError
                # and escape the ValueError-to-AuthConfigError translation this whole block
                # exists to stay inside.
                raise ValueError(
                    f"subject_tenants[{subject!r}] names non-string tenant(s) {mistyped}"
                )
            padded = sorted(t for t in tenants if not t or t != t.strip())
            if padded:
                # `validate` REFUSES a padded tenant claim rather than trimming it, so a
                # padded value here could never match.
                raise ValueError(
                    f"subject_tenants[{subject!r}] names {padded}, which is empty or padded "
                    f"and could never match a tenant claim"
                )
            if self.allowed_tenants is not None:
                # Un-matchable configuration, same treatment as a padded allowlist entry: the
                # allowlist would refuse that tenant anyway, so a binding pointing at it reads
                # as provisioning while refusing at every request.
                outside = sorted(tenants - self.allowed_tenants)
                if outside:
                    raise ValueError(
                        f"subject_tenants[{subject!r}] names {outside}, which is not in "
                        f"allowed_tenants; that subject could never reach it"
                    )

    def _validate_subject_clearance(self) -> None:
        if not isinstance(self.subject_clearance, Mapping) or not self.subject_clearance:
            raise ValueError("subject_clearance must be a non-empty mapping of sub -> clearance")
        for subject, grant in self.subject_clearance.items():
            if not isinstance(subject, str) or not subject or subject != subject.strip():
                raise ValueError(f"subject_clearance key {subject!r} is empty, padded or not a string")
            if (
                not isinstance(grant, tuple)
                or len(grant) != 2
                or grant[0] not in CLEARANCE_LEVELS
                or not isinstance(grant[1], bool)
            ):
                raise ValueError(
                    f"subject_clearance[{subject!r}] must be (clearance, egress_allowed) with a "
                    f"clearance in {sorted(CLEARANCE_LEVELS)}"
                )
