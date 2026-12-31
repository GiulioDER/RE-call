from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from itertools import permutations

import pytest

from recall import security_policy
from recall.scope import Scope
from recall.security_policy import (
    AccessContext,
    SourceRule,
    SourceSecurityPolicy,
    access_context_from_environment,
    load_source_policy,
)
from recall.embeddings import HashingEmbedder
from recall.index import IndexStats, Indexer
from recall.extraction import ExtractedBlock
from recall.generations import _secure_generation_text
from tests.test_hosted_screening import LIVE


class _Store:
    def __init__(self) -> None:
        self.known: dict[str, str] = {}
        self.chunks = []

    def source_content_hashes(self):
        return dict(self.known)

    def replace_sources(self, sources, chunks, embeddings):
        self.chunks.extend(chunks)
        return len(chunks)

    def analyze_if_stale(self, modified):
        return True

    def delete_sources(self, sources):
        return 0


def _policy() -> SourceSecurityPolicy:
    return SourceSecurityPolicy(
        (
            SourceRule(
                "finance",
                classification="confidential",
                principals=frozenset({"alice"}),
                redactions=("email", "secret"),
            ),
            SourceRule("public", classification="public"),
        )
    )


def test_policy_denies_unmatched_sources_and_wrong_principals() -> None:
    policy = _policy()
    context = AccessContext("bob", "tenant", clearance="restricted")
    assert not policy.decide("finance/budget.md", context).allowed
    assert not policy.decide("private/plan.md", context).allowed


def test_policy_rejects_duplicate_normalized_prefixes() -> None:
    with pytest.raises(ValueError, match="duplicate prefixes"):
        SourceSecurityPolicy((SourceRule("docs"), SourceRule("/docs/")))


def test_policy_digest_is_independent_of_rule_and_set_order() -> None:
    """Rule order, principals and purposes do not move the digest.

    Changed by DAT-002 (CCA hunt 20261031T190444Z): this test used to assert that REDACTION order
    did not move it either, which pinned the defect. The order gave different text before rules
    version 4, and it is still part of the digest a stored chunk is read under
    (`tests/test_cca_hunt_storage_core.py::test_redaction_order_is_part_of_both_policy_digests`).
    """
    first = SourceRule(
        "docs",
        redactions=("phone", "email"),
        principals=frozenset({"alice", "bob"}),
        purposes=frozenset({"retrieval", "indexing"}),
    )
    second = SourceRule(
        "private",
        redactions=("secret",),
        principals=frozenset({"admin"}),
        purposes=frozenset({"erasure"}),
    )
    assert SourceSecurityPolicy((first, second)).digest == SourceSecurityPolicy(
        (
            SourceRule(
                "private",
                redactions=("secret",),
                principals=frozenset({"admin"}),
                purposes=frozenset({"erasure"}),
            ),
            SourceRule(
                "docs",
                redactions=("phone", "email"),
                principals=frozenset({"bob", "alice"}),
                purposes=frozenset({"indexing", "retrieval"}),
            ),
        )
    ).digest


def test_security_environment_rejects_malformed_egress_boolean() -> None:
    with pytest.raises(ValueError, match="RECALL_EGRESS_ALLOWED"):
        access_context_from_environment("tenant", {"RECALL_EGRESS_ALLOWED": "enabled"})


def test_redaction_happens_as_a_policy_operation() -> None:
    policy = _policy()
    context = AccessContext("alice", "tenant", clearance="confidential")
    text, decision = policy.redact(
        "finance/budget.md", "email alice@example.com api_key=secret-value", context
    )
    assert "alice@example.com" not in text
    assert "secret-value" not in text
    assert decision.policy_digest == policy.digest


def test_authorized_scope_is_a_hard_sql_scope() -> None:
    policy = _policy()
    context = AccessContext("alice", "tenant", clearance="confidential")
    scope = policy.constrain_scope(Scope(folder="finance"), context)
    sql, params = scope.predicate("c")
    assert "scope_source_prefix_0" in sql
    assert "finance" in params["scope_source_prefix_0"]
    assert "AND" in sql
    assert params["scope_security_policy_digest"] == policy.digest
    assert " ~ %(scope_source_prefix_0)s" in sql
    assert sql.count("COALESCE(NULLIF") == len(scope.source_prefixes or ())


def test_redaction_refuses_unknown_rules_and_denied_access() -> None:
    policy = SourceSecurityPolicy((SourceRule("private", redactions=("unknown",)),))
    context = AccessContext("alice", "tenant")
    with pytest.raises(ValueError, match="unknown redaction"):
        policy.redact("private/a.md", "x", context)
    with pytest.raises(PermissionError):
        policy.redact("other/a.md", "x", context)


def test_indexer_redacts_before_embedding_and_persists_policy_identity(tmp_path) -> None:
    root = tmp_path / "corpus"
    (root / "finance").mkdir(parents=True)
    source = root / "finance" / "budget.md"
    source.write_text("contact alice@example.com api_key=secret-value", encoding="utf-8")
    policy = _policy()
    store = _Store()
    Indexer(
        store,
        HashingEmbedder(dim=64),
        security_policy=policy,
        security_context=AccessContext("alice", "tenant", clearance="confidential"),
    ).index_path(root)
    assert store.chunks
    assert "alice@example.com" not in store.chunks[0].text
    assert "secret-value" not in store.chunks[0].text
    assert store.chunks[0].metadata["security_policy_digest"] == policy.digest


def test_generation_redacts_raw_and_extracted_views_before_chunking() -> None:
    policy = _policy()
    context = AccessContext("alice", "tenant", clearance="confidential")
    text, blocks = _secure_generation_text(
        "finance/budget.csv",
        "contact alice@example.com api_key=secret-value",
        (ExtractedBlock("owner alice@example.com", "table", {}),),
        policy,
        context,
    )
    assert "alice@example.com" not in text
    assert "secret-value" not in text
    assert "alice@example.com" not in blocks[0].text


def test_generation_security_refuses_a_denied_source_before_reading() -> None:
    policy = _policy()
    context = AccessContext("bob", "tenant", clearance="restricted")
    with pytest.raises(PermissionError):
        _secure_generation_text("finance/budget.csv", "secret", (), policy, context)


def test_policy_booleans_share_the_environment_vocabulary(tmp_path) -> None:
    """CODE-010: every security boolean accepts one vocabulary, and a blank one is refused.

    Red proof: failed on 3ada1afd0, where recall.security_policy._strict_bool accepted only
    0, 1, false and true, with ValueError on RECALL_EGRESS_ALLOWED=yes.
    """
    assert access_context_from_environment("t", {"RECALL_EGRESS_ALLOWED": "yes"}).egress_allowed is True
    assert access_context_from_environment("t", {"RECALL_EGRESS_ALLOWED": "off"}).egress_allowed is False
    policy = tmp_path / "policy.json"
    policy.write_text('{"default_deny": " ", "rules": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="default_deny must be a boolean"):
        load_source_policy({"RECALL_SOURCE_POLICY_FILE": str(policy)})
    with pytest.raises(ValueError, match="RECALL_EGRESS_ALLOWED must be a boolean"):
        access_context_from_environment("t", {"RECALL_EGRESS_ALLOWED": "maybe"})


def test_a_classification_that_is_a_list_is_refused_as_any_invalid_one(tmp_path) -> None:
    """The commands turn a ValueError of the loader into a refusal; any other type escapes them.

    Proof: red_proofs.toml#policy-classification-type-checked-first.
    """
    policy = tmp_path / "policy.json"
    rule = {"prefix": "a", "principals": [], "purposes": [], "redactions": [], "classification": ["internal"]}
    policy.write_text(json.dumps({"rules": [rule]}), encoding="utf-8")
    refusal: Exception | None = None
    try:
        load_source_policy({"RECALL_SOURCE_POLICY_FILE": str(policy)})
    except (TypeError, ValueError) as exc:
        refusal = exc
    assert (type(refusal), str(refusal)) == (ValueError, "source policy rule 0 classification is invalid")


def test_enterprise_startup_refuses_without_a_source_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """DOC-002: the enterprise control plane must not serve without source authorization.

    docs/SECURITY_MODEL.md promises the refusal; PR 603 added it and PR 604's merge lost it.
    Red proof: failed on 3ada1afd0 (recall_mcp.server._make_lifespan loaded no policy and went on
    to open stores) with psycopg.OperationalError from the unreachable DSN instead of the refusal.
    """
    import asyncio

    from recall_mcp import server
    from recall_mcp.settings import Settings

    env = {
        "RECALL_ENTERPRISE_CONTROL_PLANE": "1",
        "RECALL_INDEX_MODE": "generation",
        "RECALL_ENV": "development",
        "RECALL_SERVING_DSN": "postgresql://recall:recall@127.0.0.1:1/recall",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RECALL_SOURCE_POLICY_FILE", raising=False)
    lifespan = server._make_lifespan(None, settings=Settings.from_env(env))

    async def enter() -> None:
        async with lifespan(None):  # type: ignore[arg-type]  # the lifespan never reads its app argument
            pass

    with pytest.raises(RuntimeError, match="requires RECALL_SOURCE_POLICY_FILE"):
        asyncio.run(enter())


_KEY = "S3cretPw9xQ7mZ2kL8vN"


def _redact(rule: str, text: str) -> str:
    policy = SourceSecurityPolicy((SourceRule("notes", redactions=(rule,)),))
    return policy.redact("notes/a.md", text, AccessContext("alice", "t"))[0]


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        pytest.param(f'{{"dsn":"postgresql://app:{_KEY}@db","owner":"ops@example.com"}}',
                     '@db","owner":"ops@example.com"}', id="uri-in-compact-json"),
        pytest.param(f"postgresql://app:{_KEY}@db:5432,ops@example.com,3", "@db:5432,ops@example.com,3",
                     id="uri-in-csv"),
        pytest.param(f"https://{_KEY}@github.com/org/repo.git", "@github.com/org/repo.git", id="uri-token-alone"),
        pytest.param(f"postgresql://app:p@ss{_KEY}@db/x", "@db/x", id="uri-raw-at-in-password"),
        pytest.param(f'postgresql://app:pa"ss{_KEY}@db/x', "@db/x", id="uri-raw-quote-in-password"),
        pytest.param(f"Authorization: Custom {_KEY} was rotated", "was rotated", id="auth-unknown-scheme-token"),
        pytest.param(f"Authorization: {_KEY}", "Authorization: ", id="auth-token-without-scheme"),
        pytest.param("Authorization: Basic dXNlcjpwYXNzd29yZA plus prose", "plus prose", id="auth-basic"),
        pytest.param(f'{{"Authorization": "Basic it\'s{_KEY}", "next": "kept"}}', '"next": "kept"',
                     id="auth-apostrophe-in-double-quotes"),
        pytest.param(f"headers={{'Authorization': 'Bearer {_KEY}', 'X': 'kept'}}", "'X': 'kept'",
                     id="auth-single-quoted"),
        pytest.param(f'Authorization: Digest username="bob", response="{_KEY}" then prose', "then prose",
                     id="auth-digest-params"),
        pytest.param(f'"Authorization": "Bearer {_KEY}", "date": "2024-12-12"', '"date": "2024-12-12"',
                     id="auth-quoted-then-date"),
        pytest.param(f"Authorization: Basic admin:{_KEY} sent", " sent", id="auth-basic-user-colon-password"),
        pytest.param(f"Authorization: Bearer abc%2F{_KEY} sent", " sent", id="auth-bearer-percent-encoded"),
        pytest.param(f"Authorization: key={_KEY} sent", " sent", id="auth-key-equals"),
        pytest.param(f"authorization:\n  Basic {_KEY}\nnext: 1", "\nnext: 1", id="auth-value-on-next-line"),
    ],
)
def test_secret_rule_redacts_each_credential_and_stops_at_its_end(text: str, kept: str) -> None:
    """SEC-001: the credential is gone and the text after it survives.

    Proofs: red_proofs.toml#policy-userinfo-stops-at-a-closed-field,
    #policy-userinfo-host-holds-no-comma, #policy-userinfo-ends-at-the-last-at,
    #policy-auth-quote-ends-at-its-own-quote, #policy-auth-params-are-one-credential,
    #policy-secret-rule-reads-userinfo.
    """
    redacted = _redact("secret", text)
    assert _KEY not in redacted and "dXNlcjpw" not in redacted and "bob" not in redacted
    assert kept in redacted


@pytest.mark.parametrize("scheme", ["Bearer", "Basic"])
def test_secret_rule_reads_a_scheme_written_with_a_colon(scheme: str) -> None:
    """A registered scheme followed by a colon still makes its credential a secret, whatever its shape.

    red_proofs.toml#policy-auth-scheme-colon-unmakes-the-scheme
    """
    redacted = _redact("secret", f"Authorization: {scheme}: correcthorsebattery sent")
    assert "correcthorsebattery" not in redacted
    assert redacted.endswith(" sent")


@pytest.mark.parametrize("scheme", ["Bearer", "Basic"])
def test_secret_rule_reads_a_scheme_glued_to_its_credential(scheme: str) -> None:
    """`Scheme:credential` with no blank keeps the scheme and makes the rest a secret.

    red_proofs.toml#policy-auth-scheme-glued-to-its-credential
    """
    redacted = _redact("secret", f"Authorization: {scheme}:letmein sent")
    assert "letmein" not in redacted
    assert redacted.startswith(f"Authorization: {scheme}:")
    assert redacted.endswith(" sent")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Authorization: see the docs", id="auth-label-then-prose"),
        pytest.param("Authorization: Required for write endpoints", id="auth-label-then-capitalised-prose"),
        pytest.param('"Authorization": "see the docs on 2024-12-12"', id="auth-quoted-prose-with-date"),
        pytest.param('see "https://example.com", then mail bob@example.com', id="uri-quoted-then-email"),
        pytest.param("host:8080,ops@example.com http://h:8080/x", id="uri-port-then-email"),
        pytest.param('{"url":"https://example.com","owner":"ops@example.com"}', id="uri-in-compact-json-then-email"),
        pytest.param("see https://example.com|ops@team.org for help", id="uri-then-pipe-then-email"),
    ],
)
def test_secret_rule_leaves_prose_and_plain_uris_alone(text: str) -> None:
    """SEC-001 upper bound: a redaction cannot be undone, so prose stays readable.

    Proofs: red_proofs.toml#policy-auth-unknown-scheme-needs-a-token,
    #policy-userinfo-stops-at-a-closed-field.
    """
    assert _redact("secret", text) == text


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        pytest.param("call +39 06 1234 5678 today", "call [REDACTED:phone] today", id="international-with-plus"),
        pytest.param("call 555 123 4567 2026-12-12T10:00", "[REDACTED:phone] 2026-12-12T10:00",
                     id="phone-then-datetime"),
        pytest.param("2024-12-12 555 123 4567", "2024-12-12 [REDACTED:phone]", id="date-then-phone"),
        pytest.param("ext 0201-12-1234", "ext [REDACTED:phone]", id="four-two-four"),
        pytest.param("ext 0201-12-12", "ext [REDACTED:phone]", id="year-below-1000"),
        pytest.param("ext 3024-12-12", "ext [REDACTED:phone]", id="year-above-2999"),
    ],
)
def test_phone_rule_redacts_phones_beside_dates(text: str, kept: str) -> None:
    """BUG-003: a phone is redacted whole and a date beside it is not.

    Proofs: red_proofs.toml#policy-phone-keeps-its-plus, #policy-phone-runs-split-at-dates,
    #policy-phone-date-years-start-with-1-or-2.
    """
    assert kept in _redact("phone", text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("on 2024-12-12 we met", id="date"),
        pytest.param("at 2026-12-12T10:00 sharp", id="datetime-t"),
        pytest.param("at 2026-12-12 10:00:00 sharp", id="datetime-space"),
        pytest.param('"met on 2024-12-12, notes"', id="quoted-prose-with-date"),
        pytest.param("born 1850-03-14", id="year-1850"),
        pytest.param("due 2100-01-01", id="year-2100"),
        pytest.param("order 1234567890abc", id="digits-glued-to-a-word"),
    ],
)
def test_phone_rule_keeps_dates_and_datetimes(text: str) -> None:
    """BUG-003: a date in any year from 1000 to 2999 (owner, 2026-12-12) is not a phone.

    Proofs: red_proofs.toml#policy-phone-runs-split-at-dates, #policy-phone-date-years-not-only-1900s.
    """
    assert _redact("phone", text) == text


def test_a_redaction_rule_change_reindexes_but_keeps_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rules version moves the digests reuse compares; the read side digest stays.

    Proof: red_proofs.toml#policy-content-digest-follows-the-rules.
    """
    rules = (SourceRule("notes", redactions=("secret",)),)
    before = SourceSecurityPolicy(rules)
    monkeypatch.setattr(security_policy, "_REDACTION_RULES_VERSION", 999)
    after = SourceSecurityPolicy(rules)
    assert after.content_digest != before.content_digest
    assert after.build_digest != before.build_digest
    assert after.digest == before.digest


def _widen_secret_rule(monkeypatch: pytest.MonkeyPatch, widened: object) -> None:
    """Ship a secret rule that matches more, raising the rules version as a release must."""
    monkeypatch.setitem(security_policy._REDACTIONS, "secret", widened)
    monkeypatch.setattr(
        security_policy, "_REDACTION_RULES_VERSION", security_policy._REDACTION_RULES_VERSION + 1
    )


@pytest.mark.parametrize("widened", [True, False], ids=["rules-widened", "rules-unchanged"])
def test_a_widened_redaction_rule_reindexes_text_an_older_rule_stored(
    tmp_path, monkeypatch: pytest.MonkeyPatch, widened: bool
) -> None:
    """A file stored under a secret rule that missed a credential is re-indexed and re-redacted
    once the rule is widened; with the rules unchanged the same file is still skipped.

    Proof: red_proofs.toml#policy-build-digest-follows-the-rules-version,
    #index-fingerprint-folds-the-policy-build-digest.
    """
    from recall.lite.store import LiteStore

    root = tmp_path / "corpus"
    (root / "finance").mkdir(parents=True)
    (root / "finance" / "budget.md").write_text("contact api_key=secret-value", encoding="utf-8")
    store = LiteStore(tmp_path / "store" / "memory.db", dim=64, tenant="tenant")
    context = AccessContext("alice", "tenant", clearance="confidential")

    def index() -> IndexStats:
        return Indexer(
            store, HashingEmbedder(dim=64), security_policy=_policy(), security_context=context
        ).index_path(root)

    original = security_policy._REDACTIONS["secret"]
    monkeypatch.setitem(security_policy._REDACTIONS, "secret", lambda text: iter(()))
    index()
    assert any("secret-value" in chunk.text for chunk in store.iter_chunks())
    if widened:
        _widen_secret_rule(monkeypatch, original)
    stats = index()
    assert (stats.files, stats.skipped) == ((1, 0) if widened else (0, 1))
    assert any("secret-value" in chunk.text for chunk in store.iter_chunks()) is not widened


def test_a_redaction_rules_version_bump_makes_a_lite_refresh_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lite refresh with unchanged files still runs after the rules version is raised.

    Proof: red_proofs.toml#lite-policy-key-folds-the-policy-build-digest.
    """
    from recall.lite.refresh import policy_key

    context = AccessContext("local", "tenant")
    before = policy_key(_policy(), context)
    assert policy_key(_policy(), context) == before
    _widen_secret_rule(monkeypatch, security_policy._REDACTIONS["secret"])
    assert policy_key(_policy(), context) != before


def test_authorization_spans_find_each_line_end_once() -> None:
    """Reuse the line boundary for headers on the same line.

    Proof: red_proofs.toml#policy-authorization-reuses-line-end.
    """
    from recall.security_policy import _authorization_spans

    line_ends_searched = 0

    class CountedText(str):
        def find(self, sub: str, start: int = 0, end: int | None = None, /) -> int:
            nonlocal line_ends_searched
            if sub == "\n":
                line_ends_searched += 1
            return super().find(sub, start, end)

    text = CountedText(
        "Authorization: Basic demo-one Authorization: Basic demo-two\n"
        "Authorization:\n  Basic demo-three"
    )
    assert [text[start:end] for start, end in _authorization_spans(text)] == [
        "demo-one", "demo-two", "demo-three",
    ]
    assert line_ends_searched == 2


def test_secret_rule_scans_a_long_run_without_a_scheme_in_linear_time() -> None:
    """A redaction runs on a whole file, so a long dotted run must not cost a scan per word.

    Proof: red_proofs.toml#policy-uri-scheme-starts-a-run.
    """
    import time

    text = "a." * 20000
    started = time.perf_counter()
    assert _redact("secret", text) == text
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(f"passwd={_KEY} next", "[REDACTED:secret] next", id="passwd"),
        pytest.param(f"DB_PASSWD: {_KEY} next", "[REDACTED:secret] next", id="prefixed-passwd"),
        pytest.param(f"password=,{_KEY} next", "[REDACTED:secret] next", id="value-starts-with-comma"),
        pytest.param(f"token=;{_KEY} next", "[REDACTED:secret] next", id="value-starts-with-semicolon"),
        pytest.param(f"secret: , {_KEY} next", "[REDACTED:secret] next", id="comma-in-value-position"),
        pytest.param(f'password=,"{_KEY}" next', "[REDACTED:secret] next", id="comma-then-quoted"),
        pytest.param("password=,dGVzdA== next", "[REDACTED:secret] next", id="comma-then-base64-padding"),
        pytest.param("token=secret=", "[REDACTED:secret]", id="value-is-an-empty-assignment"),
        pytest.param("token=secret=, next", "[REDACTED:secret], next", id="empty-assignment-then-comma"),
        pytest.param("token=secret=,", "[REDACTED:secret],", id="empty-assignment-then-last-comma"),
        pytest.param(f"token=secret=;{_KEY} next", "token=[REDACTED:secret] next", id="chain-then-semicolon"),
        pytest.param(f"token: secret:\n  {_KEY} next", "token: [REDACTED:secret] next",
                     id="chain-then-value-on-next-line"),
    ],
)
def test_secret_rule_reads_assignments_it_used_to_miss(text: str, redacted: str) -> None:
    """The whole value is hidden, and the text after it survives.

    Proofs: red_proofs.toml#policy-secret-rule-reads-passwd,
    #policy-value-may-start-with-a-delimiter, #policy-value-may-be-an-empty-assignment,
    #policy-empty-assignment-has-no-value.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Password=;Server=db;Port=5432", id="empty-field-in-a-connection-string"),
        pytest.param('password=,"user":"bob"', id="empty-field-then-quoted-field"),
        pytest.param("connect(password=, user=1)", id="empty-argument"),
        pytest.param("connect(password=,)", id="empty-last-argument"),
        pytest.param('{"url": "x?token=;", "next": "kept"}', id="delimiter-ends-a-quoted-string"),
        pytest.param("columns password:, token:, and owner", id="labels-in-prose"),
        pytest.param("password =\n; the next setting is the host\nhost = db", id="ini-comment-line"),
        pytest.param("password = ; set at deploy time", id="ini-inline-comment"),
        pytest.param("secret:\n  token:\n", id="nested-empty-yaml"),
        pytest.param("token=,,;\n", id="delimiters-only"),
        pytest.param("mount /etc/passwd:/etc/passwd:ro", id="etc-passwd-path"),
        pytest.param("/usr/bin/passwd: permission denied", id="passwd-command-path"),
        pytest.param("run passwd to change it, then read htpasswd: the manual", id="passwd-in-prose"),
    ],
)
def test_secret_rule_leaves_an_empty_credential_field_alone(text: str) -> None:
    """An empty field, a comment after one, and the passwd file or command hold no credential.

    Proofs: red_proofs.toml#policy-delimiter-may-end-an-empty-field,
    #policy-empty-assignment-sits-on-its-line, #policy-passwd-path-is-no-credential.
    """
    assert _redact("secret", text) == text


@pytest.mark.parametrize(
    "unit", ["token=", "token=,", "token=;a ", "token = , ", "token=secret=,", "passwd=a_", "a_passwd ", ",;",
             "**token:** ", "`token=`", "__token__=", "_",
             "accessToken=", "x&_authToken=", "Pwd= ", "a__",
             'passwords: "token=" ', '"token=""', '"a, token":', '"a token":', "pwd:** ", "pwd:$", "accessToken2=", 'accesskey="s" ', "proxy_pass: http://a ",
             "token:=", "token => ", "--token ", "--token-", "token: |\n", "token: |\n  x\n", "-a", ":= ", '"--token", ',
             ": | #", "token: | #", "token\uff1a", "token\uff1a\u5bc6", "token: |\n\n", "+token: |\n+ x\n", ":!a", "token\uff1aa", '--token \\"a', '--token " ', "--max-a", "--token $("],
)
def test_secret_rule_scans_repeated_assignments_in_linear_time(unit: str) -> None:
    """A chain of labels or empty fields costs one scan, not one per label.

    Proofs: red_proofs.toml#policy-empty-assignment-reads-one-link,
    #policy-label-in-a-quoted-value-is-read-once.
    """
    import time

    def fastest(repeats: int) -> float:
        text = "token=" + unit * repeats + "x"
        runs = []
        for _ in range(5):
            started = time.perf_counter()
            _redact("secret", text)
            runs.append(time.perf_counter() - started)
        return min(runs)

    growth = fastest(1000) / fastest(250)
    assert growth < 10, f"4 times the text took {growth:.1f} times as long; linear is 4, quadratic 16"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(f"- **Password:** {_KEY} next", "- **[REDACTED:secret] next", id="bold-label-and-colon"),
        pytest.param(f"- **Password**: {_KEY} next", "- **[REDACTED:secret] next", id="bold-label"),
        pytest.param(f"**Staging DB password:** {_KEY} next", "**Staging DB [REDACTED:secret] next",
                     id="bold-opens-before-the-name"),
        pytest.param(f"***API key:*** {_KEY} next", "***[REDACTED:secret] next", id="bold-italic"),
        pytest.param(f"*Secret*: {_KEY} next", "*[REDACTED:secret] next", id="italic"),
        pytest.param(f"__Token:__ {_KEY} next", "__[REDACTED:secret] next", id="underscores"),
        pytest.param(f"~~Token~~: {_KEY} next", "~~[REDACTED:secret] next", id="struck-through"),
        pytest.param(f"`api_key`: `{_KEY}` next", "`[REDACTED:secret] next", id="code-label"),
        pytest.param(f"`api_key:` {_KEY} next", "`[REDACTED:secret] next", id="code-label-and-colon"),
        pytest.param(f"<b>Password:</b> {_KEY} next", "<b>[REDACTED:secret] next", id="html-bold"),
        pytest.param(f"<strong>DB_PASSWORD</strong> = {_KEY} next", "<strong>[REDACTED:secret] next",
                     id="html-strong"),
        pytest.param(f'**Password:** "two words {_KEY}" next', "**[REDACTED:secret] next", id="quoted-value"),
        pytest.param("**Authorization:** Basic dXNlcjpwYXNzd29yZA next",
                     "**Authorization:** Basic [REDACTED:secret] next", id="bold-authorization"),
        pytest.param("__Authorization__: Basic dXNlcjpwYXNzd29yZA next",
                     "__Authorization__: Basic [REDACTED:secret] next", id="underscored-authorization"),
    ],
)
def test_secret_rule_reads_a_label_through_its_markup(text: str, redacted: str) -> None:
    """Emphasis or code marks around a label are not its value: the credential after them is hidden.

    Proofs: red_proofs.toml#policy-secret-rule-reads-through-label-markup,
    #policy-authorization-label-may-be-marked.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("password=*** next", "[REDACTED:secret] next", id="masked-value"),
        pytest.param("password=__unset__ next", "[REDACTED:secret] next", id="underscored-value"),
        pytest.param("the `token=` parameter is optional", "the `[REDACTED:secret] parameter is optional",
                     id="code-label-in-prose"),
        pytest.param("**Password** is required", "**Password** is required", id="bold-word-in-prose"),
        pytest.param("**token_count:** 5 items", "**token_count:** 5 items", id="bold-setting"),
        pytest.param("**Authorization:** see the docs", "**Authorization:** see the docs",
                     id="bold-authorization-prose"),
    ],
)
def test_secret_rule_takes_no_prose_for_markup(text: str, redacted: str) -> None:
    """Marks nothing opened are a masked value, and a code label in prose does not cost a word.

    Proofs: red_proofs.toml#policy-label-markup-needs-its-opener,
    #policy-code-label-needs-a-token-shaped-value.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_empty_marked_label_preserves_next_paragraph(line_break: str) -> None:
    """An empty marked label cannot consume the first word of the next paragraph.

    Proof: red_proofs.toml#policy-label-markup-stops-at-paragraph-end.
    """
    paragraph_break = f"{line_break}  {line_break}"
    assert _redact("secret", f"**Password:**{paragraph_break}Choose a memorable phrase.") == (
        f"**[REDACTED:secret]{paragraph_break}Choose a memorable phrase."
    )


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(
    "text",
    [
        pytest.param("**Password:**||zebra4242", id="bold-label-and-colon"),
        pytest.param("**Password**:||zebra4242", id="bold-label"),
        pytest.param("<b>Password:</b>||zebra4242", id="html-label"),
        pytest.param("**Password:**||`zebra`", id="code-value"),
        pytest.param("**Password:**||``zebra``", id="doubled-code-value"),
        pytest.param("**Password:**||```zebra4242```", id="tripled-code-value"),
        pytest.param("**Password:**||`zebra4242 rest`", id="code-value-then-words"),
        pytest.param("**Password:**||``zebra4242 rest``", id="doubled-code-value-then-words"),
        pytest.param("**Password:**||~~~zebra4242~~~", id="tilde-wrapped-value"),
        pytest.param('**Password:**||"zebra"', id="quoted-value"),
        pytest.param("**Password:**|||  zebra4242", id="two-blank-lines"),
    ],
)
def test_marked_label_hides_a_token_shaped_value_after_a_blank_line(text: str, line_break: str) -> None:
    """A value may stand in the paragraph under its label, where a plain word is prose.

    Proofs: red_proofs.toml#policy-label-markup-reads-a-value-past-a-blank-line,
    #policy-label-markup-reads-past-every-blank-line,
    #policy-label-markup-hides-a-tilde-wrapped-value.
    """
    assert "zebra" not in _redact("secret", text.replace("|", line_break))


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("label", ["**Password**:", "<b>Password:</b>", "**Password:**"])
def test_marked_label_keeps_the_prose_after_blank_lines(label: str, line_break: str) -> None:
    """Prose under a label stays whole, however many blank lines part the two.

    Proof: red_proofs.toml#policy-label-markup-stops-at-paragraph-end.
    """
    prose = f"{line_break * 3}Choose a memorable phrase."
    assert _redact("secret", label + prose).endswith(prose)


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(
    "paragraph",
    [
        pytest.param("```|zebra4242|```", id="bare-fence"),
        pytest.param("```python3.12|zebra4242|```", id="fence-with-info"),
        pytest.param("````python3.12|zebra4242|````", id="long-fence-with-info"),
        pytest.param('```python3.12 title="~/app.py"|zebra4242|```', id="fence-with-tilde-in-info"),
        pytest.param("```python3.12", id="fence-at-text-end"),
        pytest.param("~~~python3|zebra4242|~~~", id="tilde-fence-with-info"),
        pytest.param("~~~python3 `x`|zebra4242|~~~", id="tilde-fence-with-code-in-info"),
        pytest.param('~~~python3 title="~/app.py"|zebra4242|~~~', id="tilde-fence-with-tilde-in-info"),
        pytest.param("`my zebra phrase`", id="code-phrase"),
        pytest.param("`python3 -m zebra`", id="code-command"),
        pytest.param("``python3 -m zebra``", id="doubled-code-command"),
    ],
)
def test_marked_label_keeps_a_code_paragraph_whole(paragraph: str, line_break: str) -> None:
    """A code fence or a phrase in backticks under a label keeps its opening mark and first word.

    Proofs: red_proofs.toml#policy-label-markup-keeps-a-code-fence,
    #policy-label-markup-keeps-a-code-phrase, #policy-label-markup-measures-a-word-without-its-backticks,
    #policy-label-markup-stops-at-paragraph-end.
    """
    below = f"||{paragraph}".replace("|", line_break)
    assert _redact("secret", f"**Password:**{below}") == f"**[REDACTED:secret]{below}"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(f"\"clientSecret\": ''&\"api_key\": \"{_KEY}\" next", '"[REDACTED:secret] next', id="after-an-empty-value"),
        pytest.param(f"\"password\": ''&\"api_key\": \"{_KEY}\" next", '"[REDACTED:secret] next', id="after-an-older-name"),
        pytest.param(f"'password': ''&'token' = '{_KEY}' next", "'[REDACTED:secret] next", id="single-quotes"),
        pytest.param(f'clientSecret:\n"api_key": "{_KEY}" next', "[REDACTED:secret] next", id="after-an-empty-line"),
        pytest.param(
            f'password: "clientSecret":\'\'"token": "{_KEY}" next', "[REDACTED:secret] next", id="after-an-empty-inner-value"
        ),
        pytest.param('password="token" next', "[REDACTED:secret] next", id="quoted-name-as-the-value"),
        pytest.param("password='it''token'x next", "[REDACTED:secret] next", id="quoted-name-inside-the-value"),
    ],
)
def test_secret_value_ends_before_a_quoted_label(text: str, redacted: str) -> None:
    """A quoted label after a value is read as a label, so the value it names is hidden too.

    Proof: red_proofs.toml#policy-quoted-label-ends-a-value.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(f'passwords:\n  "db password": "{_KEY}" next', "[REDACTED:secret] next", id="map-of-passwords"),
        pytest.param(f'accessToken: "abc, password": "{_KEY}" next', "[REDACTED:secret] next", id="after-a-blank"),
        pytest.param(f'DB_PASS="a b, password": "{_KEY}" next', "[REDACTED:secret] next", id="after-two-blanks"),
        pytest.param(f'"DB_PASS":"it\'s a, password": "{_KEY}" next', '"[REDACTED:secret] next', id="after-an-apostrophe"),
        pytest.param(f'password: "abc, password": "{_KEY}" next', "[REDACTED:secret] next", id="after-an-older-name"),
        pytest.param(f'accessToken: "a, clientSecret": "{_KEY}" next', "[REDACTED:secret] next", id="newer-name-inside"),
        pytest.param(
            f'accessToken: "a clientSecret=\'b, dbPassword": "{_KEY}" it\'s', "[REDACTED:secret] it's",
            id="after-a-label-with-no-quote",
        ),
        pytest.param(
            f'accessToken: "a, password": "b, token": "{_KEY}" next', "[REDACTED:secret] next", id="three-labels"
        ),
        pytest.param(
            f'password: "a, token": "b, secret": "c, api_key": "{_KEY}" next', "[REDACTED:secret] next", id="four-labels"
        ),
    ],
)
def test_secret_rule_reads_a_label_inside_a_quoted_value(text: str, redacted: str) -> None:
    """A quoted value that ends in a label of its own does not hide that label from the rule.

    Proofs: red_proofs.toml#policy-label-in-a-quoted-value-is-read,
    #policy-label-after-a-rejected-label-is-read.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(
            '{"password": "Enter your token:", "user": "bob", "host": "db1", "port": "5432", "note": "keep this"}',
            '{"[REDACTED:secret], "user": "bob", "host": "db1", "port": "5432", "note": "keep this"}',
            id="json",
        ),
        pytest.param(
            '{"password":"Enter your token:","user":"bob","note":"keep this"}',
            '{"[REDACTED:secret],"user":"bob","note":"keep this"}',
            id="compact-json",
        ),
        pytest.param(
            "{'password': 'Enter your token:', 'user': 'bob', 'note': 'keep this'}",
            "{'[REDACTED:secret], 'user': 'bob', 'note': 'keep this'}",
            id="single-quoted-dict",
        ),
        pytest.param(
            'password: "enter the token:" then "press ok"', '[REDACTED:secret] then "press ok"', id="sentence"
        ),
    ],
)
def test_secret_rule_keeps_the_fields_after_a_value_that_ends_in_a_separator(text: str, redacted: str) -> None:
    """The quote that closes a value is not the opening quote of the next one.

    Proof: red_proofs.toml#policy-label-in-a-quoted-value-needs-its-own-quote.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(
            f'DB_PASS:"x&clientSecret":"db token": "{_KEY}" next', "[REDACTED:secret] next", id="newer-names-glued"
        ),
        *(
            pytest.param(f"{name}=zebra!mysecret=, user=bob", "[REDACTED:secret], user=bob", id=name)
            for name in ("api_key", "api key", "apikey", "token", "secret", "password", "PGPASSWORD", "passwd",
                         "DB_PASSWORD", "CLIENT_SECRET_ID", "AWS_SECRET_ACCESS_KEY", "api-key", "secret_private_key",
                         "secret_signing_key", "token_value", "secret_client_access_key",
                         "secret_client_session_refresh_auth_key")
        ),
        pytest.param(f'*secret:* private_key*":{_KEY} next', "*[REDACTED:secret] next", id="newer-name-between-marks"),
    ],
)
def test_secret_rule_still_hides_what_its_earlier_names_hid(text: str, redacted: str) -> None:
    """A name read since version 5 splits no value that the earlier names hid whole.

    Proofs: red_proofs.toml#policy-earlier-names-are-still-read, #policy-earlier-marks-are-still-read,
    #policy-earlier-words-are-all-read, #policy-earlier-suffix-is-read, #policy-earlier-prefix-is-read,
    #policy-earlier-suffix-words-are-all-read, #policy-earlier-key-may-hold-a-hyphen.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize("name", ["API key", "api-key", "Private key", "access-key", "Account key"])
def test_secret_rule_reads_a_key_name_of_two_words(name: str) -> None:
    """The word that makes the name a credential may stand after a blank or a hyphen.

    Proof: red_proofs.toml#policy-word-lookahead-crosses-a-blank.
    """
    assert _redact("secret", f"set {name}: {_KEY} next") == "set [REDACTED:secret] next"


@pytest.mark.parametrize(
    "name",
    [
        "Pwd",
        "MYSQL_PWD",
        "accessToken",
        "authtoken",
        "clientSecret",
        "dbPassword",
        "passwords",
        "DB_PASSWORD_2",
        "DB_PASSWORD_2024",
        "password1",
        "GH_TOKEN_2",
        "private_key",
        "privateKey",
        "passphrase",
        "access_key",
        "AccountKey",
        "SharedAccessKey",
        "DB_PASS",
        "secretKey",
        "Secret Access Key",
        "secret_key_base",
        "Db__Password",
        "openaiApiKey",
        "xApiKey",
        "googleApiKey",
        "dbPwd",
        "userPwd",
        "userPasswd",
        "dbPasswd",
        "APIToken",
        "JWTToken",
        "IDToken",
        "secretKeyBase",
        "SecretKeyBase",
        "accessToken2",
        "accessToken_2",
        "APIToken2",
        "GH_TOKEN2",
        "APITokenValue",
        "proxy_pass",
        "SSHPASS",
        "accesskey",
        "accesstoken",
        "refreshtoken",
        "sessiontoken",
        "keyPassphrase",
    ],
)
def test_secret_rule_reads_the_credential_names_in_use(name: str) -> None:
    """camelCase, glued, numbered and vendor spellings of a credential name are all read.

    Proofs: red_proofs.toml#policy-credential-words-in-use, #policy-glued-prefix-is-read,
    #policy-credential-suffix-needs-no-underscore, #policy-credential-name-may-be-numbered,
    #policy-secret-key-may-end-in-base, #policy-double-underscore-prefix, #policy-pwd-is-a-password,
    #policy-pass-after-a-service-is-a-password, #policy-word-lookahead-knows-every-word,
    #policy-glued-api-key-is-read, #policy-glued-camel-pwd-is-read, #policy-glued-capitals-before-token,
    #policy-secret-key-base-in-camel-case, #policy-glued-token-may-be-numbered,
    #policy-prefixed-token-may-be-numbered, #policy-plural-and-passphrase-are-read,
    #policy-sshpass-in-capitals-is-a-password, #policy-glued-words-before-token,
    #policy-name-may-be-numbered-by-year.
    """
    assert _redact("secret", f"set {name}={_KEY}; next") == "set [REDACTED:secret]; next"


@pytest.mark.parametrize(
    "service",
    ["DB", "DATABASE", "SQL", "MYSQL", "MSSQL", "PG", "POSTGRES", "MONGO", "REDIS", "SMTP", "IMAP", "MAIL",
     "EMAIL", "FTP", "SFTP", "SSH", "LDAP", "PROXY", "ADMIN", "ROOT", "USER"],
)
def test_secret_rule_reads_the_password_of_each_service(service: str) -> None:
    """Proof: red_proofs.toml#policy-each-service-has-a-password."""
    assert _redact("secret", f"set {service}_PASS={_KEY}; next") == "set [REDACTED:secret]; next"


def test_secret_rule_reads_a_name_after_a_leading_underscore() -> None:
    """npm writes `_authToken=`; the value before it does not swallow the label.

    Proofs: red_proofs.toml#policy-name-may-follow-underscores, #policy-value-stops-at-an-underscored-name.
    """
    assert _redact("secret", f"//npm.example/:_authToken={_KEY} next") == "//npm.example/:_[REDACTED:secret] next"
    assert _KEY not in _redact("secret", f"token=a&_authToken= {_KEY} next")


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(f"token=a&Db__Password= {_KEY} next", "[REDACTED:secret] next", id="inside-a-name-after-a-value"),
        pytest.param(f"token=a&__authToken= {_KEY} next", "[REDACTED:secret] next", id="before-a-name-after-a-value"),
        pytest.param(f"__authToken={_KEY} next", "__[REDACTED:secret] next", id="before-a-name"),
    ],
)
def test_secret_rule_reads_a_name_with_two_underscores(text: str, redacted: str) -> None:
    """Two underscores inside or before a name keep it a name, also where a value before it must stop.

    Proofs: red_proofs.toml#policy-value-stops-at-a-double-underscore,
    #policy-value-stops-at-two-leading-underscores, #policy-name-may-follow-two-underscores.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("PWD=/home/app", id="working-directory"),
        pytest.param("PWD=$HOME/app and pwd: ${ROOT}", id="working-directory-variable"),
        pytest.param("PWD=~/app", id="working-directory-under-home"),
        pytest.param("PWD=./x", id="working-directory-under-this-one"),
        pytest.param("PWD=../x", id="working-directory-under-the-parent"),
        pytest.param("Pwd: C:\\Users\\app", id="working-directory-windows"),
        pytest.param("PWD: `/home/app`", id="working-directory-in-backticks"),
        pytest.param("`PWD`: `/home/app`", id="working-directory-and-label-in-backticks"),
        pytest.param("- **pwd:** `/srv/app`", id="working-directory-after-a-bold-label-in-backticks"),
        pytest.param("**PWD:** /home/app", id="working-directory-after-a-bold-label"),
        pytest.param("<b>PWD:</b> /home/app", id="working-directory-after-an-html-label"),
        pytest.param("PWD: <code>/srv/app</code>", id="working-directory-in-a-code-tag"),
        pytest.param("<b>PWD:</b> <code>/srv/app</code>", id="working-directory-and-label-in-tags"),
        pytest.param("PWD: **/srv/app**", id="working-directory-in-bold"),
        pytest.param("PWD: **~/app**", id="working-directory-under-home-in-bold"),
        pytest.param("PWD: <b>/srv/app</b>", id="working-directory-in-a-bold-tag"),
        pytest.param("PWD=`pwd`", id="working-directory-from-the-command"),
        pytest.param("PWD=%CD%", id="working-directory-cmd-variable"),
        pytest.param("pwd: .", id="working-directory-dot"),
        pytest.param("PWD=. make", id="working-directory-dot-before-a-command"),
        pytest.param('{"pwd": "."}', id="working-directory-dot-in-json"),
        pytest.param("pwd: ~", id="working-directory-home"),
        pytest.param("pwd=$dir/x", id="working-directory-lowercase-variable"),
        pytest.param("pwd=$cwd x", id="working-directory-variable-cwd"),
        pytest.param("pwd=$pwd x", id="working-directory-variable-pwd"),
        pytest.param("pwd=$path x", id="working-directory-variable-path"),
        pytest.param("pwd=$root x", id="working-directory-variable-root"),
        pytest.param("pwd=$home x", id="working-directory-variable-home"),
        pytest.param("pwd: `.`", id="working-directory-dot-in-backticks"),
        pytest.param("f(pwd=.)", id="working-directory-dot-before-a-bracket"),
        pytest.param("(pwd: $dir)", id="working-directory-variable-before-a-bracket"),
        pytest.param("pwd = os.getcwd()", id="working-directory-python-call"),
        pytest.param("pwd = Path.cwd().resolve()", id="working-directory-python-call-chain"),
        pytest.param("pwd := os.Getwd()", id="working-directory-go-call"),
        pytest.param(r"PWD=\\server\share", id="working-directory-unc"),
        pytest.param(r'{"pwd": "\\\\server\\share"}', id="working-directory-unc-in-json"),
        pytest.param("bash: pwd: too many arguments", id="pwd-command-error"),
        pytest.param("pwd: command not found", id="pwd-command-not-found"),
        pytest.param("-bash: pwd: write error: Broken pipe", id="pwd-command-write-error"),
        pytest.param(r"pwd: .\src", id="working-directory-dot-backslash"),
        pytest.param(r"pwd: ~\src", id="working-directory-home-backslash"),
        pytest.param('"PWD: ."', id="working-directory-dot-in-a-quoted-string"),
        pytest.param("'pwd=.'", id="working-directory-dot-in-a-single-quoted-string"),
        pytest.param("""'{"pwd": "."}'""", id="working-directory-dot-in-quoted-json"),
        pytest.param("pwd: error retrieving current directory: getcwd: cannot access", id="pwd-command-error-unreadable"),
        pytest.param("bash: pwd: ignoring non-option arguments", id="pwd-command-error-ignored-arguments"),
        pytest.param(r'{"cmd": "export PWD=\"/srv/app\" && ls"}', id="working-directory-in-escaped-quotes"),
        pytest.param(r'{"cmd": "pwd=\".\""}', id="working-directory-dot-in-escaped-quotes"),
        pytest.param(r"export PWD=\\'$dir\\' next", id="working-directory-after-two-backslashes"),
        pytest.param(r'{"conf": "proxy_pass=\"http://b\""}', id="proxy-pass-url-in-escaped-quotes"),
        pytest.param(r'{"html": "<a accesskey=\"s\">Save</a>"}', id="keyboard-key-in-escaped-quotes"),
        pytest.param(r'{"cmd": "sh -c \"pwd=os.getcwd()\""}', id="working-directory-before-an-escaped-quote"),
        pytest.param(r'{"html": "<i title=\"accesskey: s\">"}', id="keyboard-key-before-an-escaped-quote"),
        pytest.param(r'PWD="C:\"', id="working-directory-drive-root"),
        pytest.param(r'{"pwd": "C:\\"}', id="working-directory-drive-root-in-json"),
        pytest.param(r'pwd="$dir\"', id="working-directory-variable-then-a-backslash"),
        pytest.param(r'x="pwd=C:\" y', id="working-directory-drive-root-in-a-quoted-string"),
        pytest.param(r'PWD: `C:\`.', id="working-directory-drive-root-in-backticks-before-a-full-stop"),
        pytest.param(r'PWD="C:\"&&ls', id="working-directory-drive-root-before-a-command"),
        pytest.param(r'<x pwd="C:\">', id="working-directory-drive-root-in-an-attribute"),
        pytest.param(r'{"a":{"b":{"c":{"pwd":"C:\\"}}}}', id="working-directory-drive-root-in-nested-json"),
        pytest.param('<a accesskey="\'">', id="keyboard-key-is-a-quote"),
        pytest.param("pass: 12, fail: 3", id="passed-count"),
        pytest.param("first_pass: rerank", id="pass-as-a-step"),
        pytest.param("~/.pgpass: mode 0600", id="pgpass-file"),
        pytest.param("tokens: 512, max_tokens: 4096", id="token-budget"),
        pytest.param("token_count: 5", id="token-count"),
        pytest.param("token1: noun, token_2: verb", id="numbered-words"),
        pytest.param("token2024: 5", id="word-numbered-by-year"),
        pytest.param("max_token2048: 5", id="token-length"),
        pytest.param("n_token_4096: 3.2", id="token-length-after-an-underscore"),
        pytest.param("tokenizer: bpe, secretary: Ann", id="longer-words"),
        pytest.param("private_key_path: keys/a.pem", id="key-path"),
        pytest.param("passwordless: true", id="passwordless"),
        pytest.param("OLDPWD=/a", id="old-working-directory"),
        pytest.param("OLDPWD=build", id="old-working-directory-relative"),
        pytest.param("dbPwd=/a", id="glued-pwd-before-a-path"),
        pytest.param("chpasswd: the manual", id="chpasswd-command"),
        pytest.param("htpasswd=/etc/x", id="htpasswd-file"),
        pytest.param("MAXTokens: 5", id="glued-token-budget"),
        pytest.param("mytoken: 5", id="glued-token-without-its-capital"),
        pytest.param("apiKeys: 3", id="key-count"),
        pytest.param("APITokenCount: 5, IDTokenizer: x", id="longer-words-after-capitals"),
        pytest.param("proxy_pass: http://localhost:8080/api", id="proxy-pass-url"),
        pytest.param("proxy_pass = 'https://up'", id="proxy-pass-quoted-url"),
        pytest.param("- **proxy_pass:** `http://up`", id="proxy-pass-url-after-a-bold-label"),
        pytest.param("sshpass: a tool, sshpass=1.09", id="sshpass-command"),
        pytest.param('<a accesskey="s">Save</a>', id="keyboard-key"),
        pytest.param('<a accesskey="">Save</a>', id="keyboard-key-is-empty"),
        pytest.param(r'{"html": "<a accesskey=\"\">Save</a>"}', id="keyboard-key-is-empty-in-escaped-quotes"),
        pytest.param("accesskey=`s` next", id="keyboard-key-in-backticks"),
        pytest.param("(accesskey: s)", id="keyboard-key-before-a-bracket"),
        pytest.param('{accesskey: "s"}', id="quoted-keyboard-key-before-a-bracket"),
        pytest.param("<button accesskey='s'/> <a accesskey=s>", id="keyboard-key-in-other-quotes"),
    ],
)
def test_secret_rule_leaves_names_that_only_look_like_credentials_alone(text: str) -> None:
    """A directory after `PWD`, a pass count, a token budget and a longer word hold no credential.

    Proofs: red_proofs.toml#policy-pwd-before-a-path-is-a-directory, #policy-pass-needs-a-service,
    #policy-pgpass-is-a-file, #policy-numbered-token-needs-a-prefix, #policy-glued-pwd-needs-its-capital,
    #policy-directory-follows-a-closing-mark, #policy-directory-may-stand-in-backticks,
    #policy-directory-may-be-a-whole-value, #policy-directory-may-follow-a-backslash,
    #policy-directory-may-be-a-network-share, #policy-pwd-command-error-is-no-password,
    #policy-proxy-pass-url-is-no-password, #policy-sshpass-is-a-command, #policy-keyboard-key-is-no-credential,
    #policy-value-quote-may-be-escaped, #policy-directory-may-end-in-a-backslash,
    #policy-keyboard-key-may-be-a-quote, #policy-directory-may-be-a-relative-path,
    #policy-directory-variable-has-one-of-six-endings, #policy-directory-may-stand-before-a-bracket,
    #policy-directory-may-follow-an-opening-tag, #policy-directory-may-be-bold,
    #policy-keyboard-key-may-be-empty, #policy-keyboard-key-may-stand-before-a-bracket,
    #policy-numbered-token-has-at-most-three-digits.
    """
    assert _redact("secret", text) == text


@pytest.mark.parametrize("mark", ["_", "__"])
def test_secret_rule_hides_a_token_in_italics(mark: str) -> None:
    """An underscore is a word character, so a token in `_..._` has no word edge of its own.

    Proof: red_proofs.toml#token-span-reads-through-underscores.
    """
    text = f"Use {mark}{LIVE['a GitHub token']}{mark} now"
    assert _redact("secret", text) == f"Use {mark}[REDACTED:secret]{mark} now"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("Use _sk-" + "ant-A1b2C3d4E5f6G7h8I9j0K1l2M3n4-_A1b2C3d4E5f6G7h8I9j0K1l2M3n4_ now",
                     "Use _[REDACTED:secret]_ now", id="hyphen-then-underscore"),
        pytest.param("Use _AI" + "zaA1b2C3d4E5f6G7h-_I9j0K1l2M3n4P5q6R7_ now",
                     "Use _[REDACTED:secret]_ now", id="hyphen-then-underscore-in-a-fixed-length"),
        pytest.param("Use __AI" + "zaA1b2C3d4E5f6G7h_-I9j0K1l2M3n4P5q6R7__ now",
                     "Use __[REDACTED:secret]__ now", id="underscore-then-hyphen-in-bold"),
        pytest.param("Use _AI" + "zaA1b2C3d4E5f6G7h-_I9j0K1l2M3n4P5q6R-_ now",
                     "Use _[REDACTED:secret]_ now", id="hyphen-at-the-end"),
        pytest.param("x-_gh" + "p_" + "a1B2" * 9 + "_ y", "x-_[REDACTED:secret]_ y", id="italics-after-a-hyphen"),
        pytest.param("Use _sk-" + "ant-A1b2C3d4E5f6G7h8I9j0K1l2M3n4_-rotated on monday",
                     "Use _[REDACTED:secret] on monday", id="words-joined-by-a-hyphen-go-too"),
    ],
)
def test_secret_rule_hides_a_token_in_italics_beside_a_hyphen(text: str, redacted: str) -> None:
    """One reading takes an underscore with a hyphen on its outer side for a mark, another for part of the token.

    Proofs: red_proofs.toml#token-span-reads-underscores-beside-a-hyphen-as-text,
    #token-span-reads-underscores-beside-a-hyphen-as-marks.
    """
    assert _redact("secret", text) == redacted


_KEY_BODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC\nBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj\nq83Zk1w="
_KEY_BEGIN, _KEY_END = ("-----" + edge + " PRIVATE KEY-----" for edge in ("BEGIN", "END"))


def _pem(prefix: str = "", *, label: str = "", body: str = _KEY_BODY) -> str:
    """A private key with `prefix` before each line."""
    lines = [_KEY_BEGIN, *body.split("\n"), _KEY_END]
    return "\n".join(prefix + line for line in lines).replace(" PRIVATE", f" {label}PRIVATE")


@pytest.mark.parametrize("rule", sorted(set(LIVE) - {"a private key"}))
def test_secret_rule_hides_a_bare_token(rule: str) -> None:
    """A token its vendor's shape identifies is hidden whole with no label beside it.

    Proofs: red_proofs.toml#policy-secret-rule-reads-bare-tokens,
    #token-span-covers-a-jwt-signature.
    """
    assert _redact("secret", f"Use {LIVE[rule]} for the deploy.") == "Use [REDACTED:secret] for the deploy."


def test_secret_rule_hides_a_signature_of_every_base64url_character() -> None:
    """The signature of a signed token may hold digits, a hyphen and an underscore.

    Proof: red_proofs.toml#token-span-reads-every-character-of-a-jwt-signature.
    """
    token = LIVE["a signed token (JWT)"] + "k9Tq-Lw_Zm4"
    assert _redact("secret", f"Use {token} for the deploy.") == "Use [REDACTED:secret] for the deploy."


def test_secret_rule_hides_a_signed_token_after_a_placeholder_word() -> None:
    """The word before a signed token is no part of it, so it neither excuses the token nor goes with it.

    Proofs: red_proofs.toml#token-span-reads-only-the-token-for-a-placeholder,
    #token-span-starts-at-the-token.
    """
    text = f"id example-{LIVE['a signed token (JWT)']} x"
    assert _redact("secret", text) == "id example-[REDACTED:secret] x"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("See docs/sk-learn-pipeline-with-custom-transformers-guide.md now",
                     "See docs/[REDACTED:secret].md now", id="file-name"),
        pytest.param("See https://example.org/harrisburg-pa-emergency-management-agency-annual-report-2024 now",
                     "See https://example.org/harrisburg-[REDACTED:secret] now", id="prefix-after-a-hyphen-in-a-web-address"),
        pytest.param("See docs/sk-learn-pipeline-guide.md now", "See docs/sk-learn-pipeline-guide.md now", id="short-name-stays"),
    ],
)
def test_secret_rule_hides_a_long_name_after_a_key_prefix(text: str, redacted: str) -> None:
    """A name as long as a key goes like one; the short name that stays is a control, so no row names it.

    Proof: red_proofs.toml#policy-secret-rule-reads-bare-tokens.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param(f"a\n{_KEY_BEGIN}\n{_KEY_BODY}\n{_KEY_END}\nb", "a\n[REDACTED:secret]\nb", id="pem"),
        pytest.param(f"> {_KEY_BEGIN}\n> {_KEY_BODY[:32]}\n> {_KEY_END}\nb", "> [REDACTED:secret]\nb", id="quoted"),
        pytest.param(f"'{_KEY_BEGIN}\\n{_KEY_BODY[:32]}\\n{_KEY_END}'", "'[REDACTED:secret]'", id="escaped-breaks"),
        pytest.param(f"{_KEY_BEGIN}\n{_KEY_BODY[:65]}\n\nThe rest is lost.",
                     "[REDACTED:secret]\n\nThe rest is lost.", id="no-end-line"),
        pytest.param(f"{_KEY_BEGIN}\nMC4C+QAw/QYDK2VwBCIEIGTd7FguoV8=\n\nThe rest is lost.",
                     "[REDACTED:secret]\n\nThe rest is lost.", id="no-end-line-with-plus-slash-and-padding"),
        pytest.param(f"'{_KEY_BEGIN}\\r\\n{_KEY_BODY[:32]}\\r\\n{_KEY_BODY[33:65]}'", "'[REDACTED:secret]'",
                     id="escaped-breaks-with-no-end-line"),
        pytest.param(f"{_KEY_BEGIN}\n{_KEY_BODY[:16]}\n{_KEY_BODY[16:32]}\n\nThe rest is lost.",
                     "[REDACTED:secret]\n\nThe rest is lost.", id="16-a-line-with-no-end-line"),
        pytest.param(f"> {_KEY_BEGIN}\n> {_KEY_BODY[:32]}\n\nThe rest is lost.",
                     "> [REDACTED:secret]\n\nThe rest is lost.", id="quoted-with-no-end-line"),
        pytest.param(f"{_KEY_BEGIN}\n{_KEY_BODY[:32]}\n{_KEY_BEGIN}\n{_KEY_BODY}\n{_KEY_END} b",
                     "[REDACTED:secret]\n[REDACTED:secret] b", id="cut-key-then-whole-key"),
        pytest.param(_pem(body="MHcCAQEEIQ7+x/Rb2mW9tK+e/Zc4Hj8s") + " b", "[REDACTED:secret] b", id="plus-and-slash-in-the-body"),
        pytest.param(_pem("-", label="RSA ") + "\nend", "-[REDACTED:secret]\nend", id="removed-lines-of-a-diff"),
        pytest.param(_pem("-    ") + "\nend", "-    [REDACTED:secret]\nend", id="indented-removed-lines-of-a-diff"),
        pytest.param(_pem(body=f"-----\n{_KEY_BODY}\n-----") + " b", "[REDACTED:secret] b", id="dashes-around-the-body"),
        pytest.param(_pem(label="___ ") + " b", "[REDACTED:secret] b", id="underscores-for-a-label"),
        pytest.param(f"`{_KEY_BEGIN}` is read by normalizeLineEndings, `{_KEY_END}` too", "`[REDACTED:secret]` too",
                     id="long-name-between-both-lines-goes-too"),
        pytest.param(f"Look for {_KEY_BEGIN}\n/etc/ssl/private/server.key holds it",
                     "Look for [REDACTED:secret].key holds it", id="path-after-a-lone-first-line-goes-too"),
        pytest.param(f"{_KEY_BEGIN}\n{_KEY_BODY[:32]}\n\nResponsibilities are listed here.",
                     "[REDACTED:secret] are listed here.", id="long-word-after-a-cut-key-goes-too"),
    ],
)
def test_secret_rule_hides_the_body_of_a_private_key(text: str, redacted: str) -> None:
    """The key is its body, not the line that announces it.

    Proofs: red_proofs.toml#token-span-covers-a-key-to-its-end-line,
    #token-span-covers-a-key-with-no-end-line, #token-span-reads-a-quoted-key,
    #token-span-reads-every-base64-character-of-a-key-with-no-end-line,
    #token-span-reads-plus-and-slash-in-a-key-body,
    #token-span-reads-written-breaks-in-a-key-with-no-end-line,
    #token-span-covers-a-cut-key-of-16-a-line,
    #token-span-finds-an-end-line-past-other-dashes, #token-span-stops-at-the-next-first-line,
    #token-span-reads-the-end-line-where-it-read-the-first.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("The example key is AKIA" + "IOSFODNN7EXAMPLE.", id="documented-example"),
        pytest.param(f"A file that starts with `{_KEY_BEGIN}` is refused.", id="begin-line-in-prose"),
        pytest.param(f"It sits between `{_KEY_BEGIN}` and `{_KEY_END}`.", id="both-lines-in-prose"),
        pytest.param(f"The file starts with\n{_KEY_BEGIN}\nstraightforward text follows.", id="word-after-a-lone-first-line"),
        pytest.param(f"From `{_KEY_BEGIN}` it is straightforward to reach `{_KEY_END}`.", id="word-between-both-lines"),
        pytest.param("Commit 541d5dcd7f0a4b1e8c93d2f6a7b8c9d0e1f2a3b4 fixed it.", id="git-sha"),
    ],
)
def test_secret_rule_leaves_text_about_tokens_alone(text: str) -> None:
    """Text about a token holds none.

    Proofs: red_proofs.toml#token-span-skips-placeholders, #token-span-needs-a-key-body,
    #token-span-skips-a-lone-first-line, #token-span-keeps-a-word-after-a-lone-first-line,
    #token-span-keeps-a-word-between-both-lines.
    """
    assert _redact("secret", text) == text


def _lines(body: str, width: int = 64) -> list[str]:
    return [_KEY_BEGIN, *(body[at : at + width] for at in range(0, len(body), width)), _KEY_END]


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(lambda body: "\n".join(_lines(body)), id="plain"),
        pytest.param(lambda body: "-" + "\n-".join(_lines(body)), id="removed-lines-of-a-diff"),
        pytest.param(lambda body: "+" + "\n+".join(_lines(body)), id="added-lines-of-a-diff"),
        pytest.param(lambda body: "> " + "\n> ".join(_lines(body)), id="quoted"),
        pytest.param(lambda body: "\n".join(_lines(body, 16)), id="16-a-line"),
        pytest.param(lambda body: '{"key": "' + "\\n".join(_lines(body)) + '"}', id="json"),
        pytest.param(lambda body: "\n".join(f"12:00:00 INFO loader: {line}" for line in _lines(body)), id="log-prefix"),
        pytest.param(lambda body: "| " + " | ".join(_lines(body)) + " |", id="table-row"),
        pytest.param(lambda body: " ".join(_lines(body)), id="one-line-with-blanks"),
    ],
)
def test_secret_rule_hides_a_random_private_key_in_every_layout(layout: Callable[[str], str]) -> None:
    """No 16 characters in a row of a complete key stay in any of these layouts.

    Proofs: red_proofs.toml#token-span-finds-an-end-line-past-other-dashes,
    #token-span-covers-a-key-to-its-end-line.
    """
    draw = random.Random(2)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    for head, size in (("MC4CAQAwBQYDK2VwBCIEI", 43), ("MIIEvQIBADANBgkqhkiG9w0BAQEFAASC", 1592)) * 3:
        body = head + "".join(draw.choices(letters, k=size))
        left = _redact("secret", layout(body))
        assert "[REDACTED:secret]" in left
        assert not [at for at in range(len(body) - 15) if body[at : at + 16] in left]


@pytest.mark.parametrize("order", [("phone", "secret"), ("secret", "phone")])
def test_a_token_that_holds_a_phone_is_hidden_whole(order: tuple[str, ...]) -> None:
    """The digits of a token can read as a phone; the token is hidden whole in either order.

    Proof: red_proofs.toml#policy-secret-rule-reads-bare-tokens.
    """
    token = "xox" + "b-123456789012-1234567890123-" + _KEY
    policy = SourceSecurityPolicy((SourceRule("notes", redactions=order),))
    text = f"Use {token} or call 555 123 4567 now"
    redacted = policy.redact("notes/a.md", text, AccessContext("alice", "t"))[0]
    assert redacted == "Use [REDACTED:secret] or call [REDACTED:phone] now"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("proxy_pass: http://bob:pw@h/x", "proxy_pass: http://[REDACTED:secret]@h/x", id="proxy-pass-userinfo"),
        pytest.param('accesskey="s K9zebra77"', "[REDACTED:secret]", id="access-key-with-a-blank"),
        pytest.param('accesskey=""K9zebra77', "[REDACTED:secret]", id="access-key-after-an-empty-pair-of-quotes"),
        pytest.param("accesskey=s/K9zebra77", "[REDACTED:secret]", id="access-key-with-a-slash"),
        pytest.param("accessKey = , K9zebra77", "[REDACTED:secret]", id="access-key-after-a-comma"),
        pytest.param(r'accesskey=\"K9zebra77\"', "[REDACTED:secret]", id="access-key-in-escaped-quotes"),
        pytest.param(r'accesskey=\"s"', "[REDACTED:secret]", id="access-key-closed-by-a-plain-quote"),
        pytest.param(r'accesskey="\"K9zebra77"', "[REDACTED:secret]", id="access-key-after-an-escaped-quote"),
        pytest.param(r'proxy_pass=\"hunter2zebra\"', "[REDACTED:secret]", id="proxy-password-in-escaped-quotes"),
    ],
)
def test_secret_rule_reads_a_credential_in_a_value_it_may_leave(text: str, redacted: str) -> None:
    """The user and password of a proxy URL, and an access key that only starts with one character.

    Proofs: red_proofs.toml#policy-proxy-pass-url-is-no-password, #policy-keyboard-key-is-closed-by-its-quote,
    #policy-keyboard-key-is-the-whole-value, #policy-keyboard-key-is-a-letter-or-digit,
    #policy-value-quote-closes-as-it-opened.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("**PWD:** hunter2zebra", "**[REDACTED:secret]", id="after-a-bold-label"),
        pytest.param("`pwd`: `hunter2zebra`", "`[REDACTED:secret]", id="in-backticks"),
        pytest.param("DB_PWD: `hunter2zebra`", "[REDACTED:secret]", id="prefixed-name-in-backticks"),
        pytest.param("PWD: **/srv**K9zebra77", "[REDACTED:secret]", id="bold-path-then-more"),
        pytest.param("PWD: **hunter2zebra**", "[REDACTED:secret]", id="in-bold"),
        pytest.param("PWD: <code>hunter2zebra</code>", "[REDACTED:secret]", id="in-a-code-tag"),
        pytest.param('pwd: "command K9zebra77"', "[REDACTED:secret]", id="starts-like-a-command-error"),
        pytest.param("passwd = None", "[REDACTED:secret]", id="passwd-is-no-directory-name"),
        pytest.param("pwd=.Secret1", "[REDACTED:secret]", id="starts-with-a-dot"),
        pytest.param("pwd=~Secret1", "[REDACTED:secret]", id="starts-with-a-tilde"),
        pytest.param("pwd=$ecret1", "[REDACTED:secret]", id="starts-with-a-dollar"),
        pytest.param("pwd=$dirSecret1", "[REDACTED:secret]", id="starts-like-a-variable"),
        pytest.param("pwd=%CD%Secret1", "[REDACTED:secret]", id="starts-like-a-cmd-variable"),
        pytest.param("pwd=.)Secret1", "[REDACTED:secret]", id="starts-with-a-dot-and-a-bracket"),
        pytest.param("pwd=os.getcwd()Secret1", "[REDACTED:secret]", id="starts-like-a-call"),
        pytest.param('pwd=".,K9zebra77"', "[REDACTED:secret]", id="double-quoted-dot-then-comma"),
        pytest.param('"pwd": "~;K9zebra77"', '"[REDACTED:secret]', id="double-quoted-tilde-then-semicolon"),
        pytest.param('DB_PWD="~ K9zebra77"', "[REDACTED:secret]", id="double-quoted-tilde-then-blank"),
        pytest.param('pwd="$dir,K9zebra77"', "[REDACTED:secret]", id="double-quoted-variable-then-comma"),
        pytest.param("pwd='..,K9zebra77'", "[REDACTED:secret]", id="single-quoted-dots-then-comma"),
        pytest.param("pwd=\".' K9zebra77\"", "[REDACTED:secret]", id="closed-by-another-quote"),
        pytest.param(r'pwd=\"hunter2zebra\"', "[REDACTED:secret]", id="escaped-quotes"),
        pytest.param(r'pwd=\"$ecret1\"', "[REDACTED:secret]", id="escaped-quote-then-a-dollar"),
        pytest.param(r"pwd=\hunter2", "[REDACTED:secret]", id="starts-with-a-backslash"),
        pytest.param(r'pwd=\"$dir"', "[REDACTED:secret]", id="escaped-quote-closed-by-a-plain-one"),
        pytest.param(r'pwd=\".\"K9zebra77\"', "[REDACTED:secret]", id="escaped-dot-then-more"),
        pytest.param(r'pwd=\"\\K9zebra77\"', "[REDACTED:secret]", id="escaped-quotes-around-backslashes"),
        pytest.param(r'pwd="C:\"K9zebra77"', "[REDACTED:secret]", id="drive-root-then-more"),
        pytest.param(r'pwd="$dir\"K9zebra77"', "[REDACTED:secret]", id="variable-and-a-backslash-then-more"),
    ],
)
def test_secret_rule_reads_a_password_that_only_starts_like_a_directory(text: str, redacted: str) -> None:
    """A mark before a value, or a directory form at its start, does not make it a directory.

    Proofs: red_proofs.toml#policy-directory-form-is-the-whole-value,
    #policy-directory-needs-its-closing-quote, #policy-value-quote-closes-as-it-opened,
    #policy-path-backslash-escapes-no-quote, #policy-directory-quote-stands-before-no-word,
    #policy-bold-directory-is-the-whole-value.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "scanned"),
    [
        pytest.param("eyJ-2026 plain words " * 50, False, id="no-name-word"),
        pytest.param("eyJ-2026 plain token " * 50, True, id="name-word"),
    ],
)
def test_secret_rule_tries_no_name_in_a_text_that_can_hold_none(
    monkeypatch: pytest.MonkeyPatch, text: str, scanned: bool,
) -> None:
    """The name patterns try every word, so they must not read a text with no word of a name.

    Proof: red_proofs.toml#policy-text-with-no-name-word-is-skipped.
    """
    read: list[int] = []

    class Counting:
        def __init__(self, pattern: re.Pattern[str]) -> None:
            self.pattern = pattern

        def finditer(self, text: str):
            read.append(len(text))
            return self.pattern.finditer(text)

        def sub(self, replace, text: str) -> str:
            read.append(len(text))
            return self.pattern.sub(replace, text)

    for name in ("_SECRET_ASSIGNMENT", "_MARKED_LABEL", "_EARLIER_ASSIGNMENT", "_EARLIER_MARKED_LABEL",
                 "_FLAG"):
        monkeypatch.setattr(security_policy, name, Counting(getattr(security_policy, name)))
    assert _redact("secret", text) == text
    assert (sum(read) > 0) is scanned


@pytest.mark.parametrize(
    "text",
    [
        "api_key: zebra4242", "token: zebra4242", "clientSecret: zebra4242", "PASSWORD: zebra4242",
        "passphrase: zebra4242", "passwd: zebra4242", "Pwd: zebra4242", "DB_PASS: zebra4242",
        "Bearer zebra4242-1234567", "Authorization: Basic zebra4242", "https://bob:zebra4242@host/x",
        pytest.param("pa\u017f\u017fword: zebra4242", id="long-s"),
        pytest.param("api_\u212aey: zebra4242", id="kelvin-sign"),
        pytest.param("AUTHOR\u0130ZAT\u0130ON: Basic zebra4242", id="dotted-capital-i"),
        pytest.param("Author\u0131zation: Basic zebra4242", id="dotless-i"),
    ],
)
def test_secret_rule_skips_no_text_that_holds_a_name(text: str) -> None:
    """The patterns ignore case as Unicode folds it, so the check before them must too.

    Proofs: red_proofs.toml#policy-name-check-folds-case, #policy-name-check-knows-every-word,
    #policy-name-check-reads-each-form-of-i.
    """
    assert "zebra4242" not in _redact("secret", text)


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param('password := "hunter pass" next', "[REDACTED:secret] next", id="walrus"),
        pytest.param("DB_PASSWORD := hunterpass next", "[REDACTED:secret] next", id="walrus-unquoted"),
        pytest.param("DB_PASSWORD ?= hunterpass next", "[REDACTED:secret] next", id="conditional"),
        pytest.param("DB_PASSWORD += hunterpass next", "[REDACTED:secret] next", id="append"),
        pytest.param('password <- "hunterpass" next', "[REDACTED:secret] next", id="left-arrow"),
        pytest.param("password\uff1ahunterpass next", "[REDACTED:secret] next", id="full-width-colon"),
        pytest.param("password\uff1dhunterpass next", "[REDACTED:secret] next", id="full-width-equals"),
        pytest.param("'password' => 'hunterpass', 'user' => 'bob'", "'[REDACTED:secret], 'user' => 'bob'", id="hash-rocket"),
        pytest.param(f"password => {_KEY} next", "[REDACTED:secret] next", id="hash-rocket-unquoted"),
        pytest.param('if password == "hunterpass": go', "if [REDACTED:secret] go", id="comparison"),
        pytest.param("password === 'hunterpass' next", "[REDACTED:secret] next", id="strict-comparison"),
        pytest.param(f"password -> {_KEY} next", "[REDACTED:secret] next", id="arrow"),
        pytest.param(f"password \u2192 {_KEY} next", "[REDACTED:secret] next", id="arrow-sign"),
        pytest.param("password: |\n  hunterpass\nuser: bob", "[REDACTED:secret]\nuser: bob", id="yaml-block"),
        pytest.param("password: >-\n  hunterpass\nuser: bob", "[REDACTED:secret]\nuser: bob", id="yaml-folded-block"),
        pytest.param("**password** := hunterpass next", "**[REDACTED:secret] next", id="marked-label"),
        pytest.param('-password := "hunter pass" next', '-[REDACTED:secret] next', id='dash-before-name-walrus'),
        pytest.param('-DB_PASSWORD ?= hunterpass next', '-[REDACTED:secret] next', id='dash-before-name-conditional'),
        pytest.param('--token => "hunterpass" next', '--[REDACTED:secret] next', id='dash-before-name-rocket'),
        pytest.param('**--accessToken**: hunterpass next', '**--[REDACTED:secret] next', id='marked-flag-label'),
        pytest.param('_password := hunterpass next', '_[REDACTED:secret] next', id='leading-underscore'),
        pytest.param('"password" := "hunterpass" next', '"[REDACTED:secret] next', id='quoted-name'),
        pytest.param('"password"\t:= "hunterpass" next', '"[REDACTED:secret] next', id='tab-before-the-sign'),
        pytest.param('password :=\n  "hunterpass"\nuser', '[REDACTED:secret]\nuser', id='value-on-the-next-line'),
        pytest.param('password\uff1a\u043f\u0430\u0440hunter9 next', '[REDACTED:secret] next', id='full-width-cyrillic'),
        pytest.param('password += 12345678hunter next', '[REDACTED:secret] next', id='append-digits-first'),
        pytest.param('if token == other: go', 'if [REDACTED:secret] other: go', id='comparison-with-a-name'),
        pytest.param('token => user next', '[REDACTED:secret] user next', id='arrow-function-or-value'),
        pytest.param('token => token.trim1(x)', '[REDACTED:secret] token.trim1(x)', id='arrow-function'),
        pytest.param('token => a1b2c3d4.size >= 3', '[REDACTED:secret] a1b2c3d4.size >= 3', id='arrow-comparison'),
        pytest.param('password\uff1a\u3000hunter22 next', '[REDACTED:secret] next', id='full-width-gap'),
        pytest.param('password\uff1a\n  hunter22 next', '[REDACTED:secret] next', id='full-width-next-line'),
        pytest.param('password\uff1a\u5bc6\u7801hunter4242 next', '[REDACTED:secret] next', id='full-width-after-chinese'),
        pytest.param('password\uff1ahunter22\uff0c\u7136\u540e next', '[REDACTED:secret]\uff0c\u7136\u540e next', id='full-width-comma-ends-the-value'),
        pytest.param('password\uff1ahunter22\u3002\u7136\u540e next', '[REDACTED:secret]\u3002\u7136\u540e next', id='full-width-stop-ends-the-value'),
        pytest.param('password\uff1a"hunter\uff0cpass" next', '[REDACTED:secret] next', id='full-width-comma-in-quotes'),
        pytest.param('password=abc\uff0chunter next', '[REDACTED:secret] next', id='full-width-comma-after-an-ascii-sign'),
        pytest.param('token\uff1ahunter22\uff0cpassword\uff1ahunter33 next', '[REDACTED:secret]\uff0c[REDACTED:secret] next', id='two-full-width-values'),
        pytest.param('`password` -> "hunterpass" next', '`[REDACTED:secret] next', id='code-name-and-arrow'),
        pytest.param('`password` ?= hunterpass next', '`[REDACTED:secret] next', id='code-name-and-conditional'),
        pytest.param('password :=\r\n  hunterpass', '[REDACTED:secret]', id='walrus-next-line-crlf'),
        pytest.param('password :=\n"hunter pass"', '[REDACTED:secret]', id='walrus-next-line-quoted'),
        pytest.param('token => abcd1234.hunter789= next', '[REDACTED:secret] next', id='arrow-dotted-token'),
        pytest.param('password += 12.34hunter next', '[REDACTED:secret] next', id='increment-with-a-fraction'),
        pytest.param("password :=\n'hunter pass'", '[REDACTED:secret]', id='walrus-next-line-single-quoted'),
        pytest.param('password :=\n  hunter== next', '[REDACTED:secret] next', id='walrus-next-line-padded'),
        pytest.param('password\uff1ahunter22\u3001\u7136\u540e next', '[REDACTED:secret]\u3001\u7136\u540e next', id='full-width-stop-3001'),
        pytest.param('password\uff1ahunter22\uff1b\u7136\u540e next', '[REDACTED:secret]\uff1b\u7136\u540e next', id='full-width-stop-ff1b'),
        pytest.param('password\uff1ahunter22\uff09\u7136\u540e next', '[REDACTED:secret]\uff09\u7136\u540e next', id='full-width-stop-ff09'),
        pytest.param('password\uff1ahunter22\u300d\u7136\u540e next', '[REDACTED:secret]\u300d\u7136\u540e next', id='full-width-stop-300d'),
        pytest.param('token => a1b2c3d4.size == 3', '[REDACTED:secret] a1b2c3d4.size == 3', id='arrow-comparison-equal'),
        pytest.param('token => a1b2c3d4.size != 3', '[REDACTED:secret] a1b2c3d4.size != 3', id='arrow-comparison-not-equal'),
        pytest.param('token => a1b2c3d4.size < 3', '[REDACTED:secret] a1b2c3d4.size < 3', id='arrow-comparison-less'),
        pytest.param('token =>\ta1b2c3d4.size\t== 3', '[REDACTED:secret]\ta1b2c3d4.size\t== 3', id='arrow-comparison-tab'),
        pytest.param('tool --token ?= a1', 'tool --[REDACTED:secret]', id='flag-and-conditional'),
        pytest.param('`password`\t:= hunterpass next', '`[REDACTED:secret] next', id='code-name-tab'),
    ],
)
def test_secret_rule_reads_a_value_after_any_separator(text: str, redacted: str) -> None:
    """The value is hidden whatever sign stands between it and its name.

    Proofs: red_proofs.toml#policy-secret-rule-reads-other-separators, #policy-yaml-block-value-is-read,
    #policy-flag-and-separator-do-not-undo-each-other, #policy-full-width-comma-ends-a-value,
    #policy-code-mark-closes-a-name, #policy-full-width-colon-reads-a-token-after-a-word,
    #policy-arrow-may-open-a-function.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("mysql --password hunter22 -u bob", "mysql --[REDACTED:secret] -u bob", id="long"),
        pytest.param("tool -password hunter!pass -u bob", "tool -[REDACTED:secret] -u bob", id="one-dash"),
        pytest.param('tool --api-key "hunter pass" run', "tool --[REDACTED:secret] run", id="quoted"),
        pytest.param("tool --db-password hunter22 run", "tool --db-[REDACTED:secret] run", id="prefixed"),
        pytest.param("tool --token hunter22; next", "tool --[REDACTED:secret]; next", id="then-delimiter"),
        pytest.param('["tool", "--password", "hunterpass", "run"]', '["tool", "--[REDACTED:secret], "run"]', id="argument-list"),
        pytest.param("tool --password \\\n  hunter22 run", "tool --[REDACTED:secret] run", id="next-line"),
        pytest.param("tool --password to-morrow9 run", "tool --[REDACTED:secret] run", id="starts-with-a-common-word"),
        pytest.param("tool --password '$ecret one' run", "tool --[REDACTED:secret] run", id="literal-dollar"),
        pytest.param("tool --password '-dashed' run", "tool --[REDACTED:secret] run", id="quoted-dash"),
        pytest.param("tool --token abc=defg run", "tool --[REDACTED:secret] run", id="holds-an-equals-sign"),
        pytest.param('tool --token abcd-efgh-ijkl-mnop-qrst run', 'tool --[REDACTED:secret] run', id='long-word'),
        pytest.param("tool --password 'hunterpass' run", 'tool --[REDACTED:secret] run', id='quoted-plain-word'),
        pytest.param('tool --password \\\nhunter22 run', 'tool --[REDACTED:secret] run', id='next-line-in-column-zero'),
        pytest.param('tool --password \\\r\n  hunter22 run', 'tool --[REDACTED:secret] run', id='next-line-crlf'),
        pytest.param('tool --password\thunter22 run', 'tool --[REDACTED:secret] run', id='tab-before-the-value'),
        pytest.param('sh -c "tool --password \\"hunter22\\" run"', 'sh -c "tool --[REDACTED:secret] run"', id='escaped-quotes'),
        pytest.param("['--token', 'hunter', 'run']", "['--[REDACTED:secret], 'run']", id='list-single-quotes'),
        pytest.param('["--token",\n "hunter", "run"]', '["--[REDACTED:secret], "run"]', id='list-over-lines'),
        pytest.param('["--token" , "hunter", "run"]', '["--[REDACTED:secret], "run"]', id='list-blank-before-comma'),
        pytest.param('tool --my-s3-token hunter2 run', 'tool --my-s3-[REDACTED:secret] run', id='three-word-prefix'),
        pytest.param('tool --database-token hunter2 run', 'tool --database-[REDACTED:secret] run', id='long-prefix'),
        pytest.param('tool --password "<hunter" run', 'tool --[REDACTED:secret] run', id='quoted-angle-bracket'),
        pytest.param('tool --password ", hunter" run', 'tool --[REDACTED:secret] run', id='quoted-value-starts-with-a-comma'),
        pytest.param("tool --password '$5hunter' run", 'tool --[REDACTED:secret] run', id='single-quoted-list-positional'),
        pytest.param('tool --password hunter7pass run', 'tool --[REDACTED:secret] run', id='holds-a-digit'),
        pytest.param('tool --password hunter=pass run', 'tool --[REDACTED:secret] run', id='holds-equals'),
        pytest.param('tool --password hunter!pass run', 'tool --[REDACTED:secret] run', id='holds-an-exclamation-mark'),
        pytest.param('tool --password hunter@pass run', 'tool --[REDACTED:secret] run', id='holds-an-at-sign'),
        pytest.param('tool --password hunter#pass run', 'tool --[REDACTED:secret] run', id='holds-a-hash'),
        pytest.param('tool --password hunter$pass run', 'tool --[REDACTED:secret] run', id='holds-a-dollar'),
        pytest.param('tool --password hunter%pass run', 'tool --[REDACTED:secret] run', id='holds-a-percent'),
        pytest.param('tool --password hunter^pass run', 'tool --[REDACTED:secret] run', id='holds-a-caret'),
        pytest.param('tool --password hunter&pass run', 'tool --[REDACTED:secret] run', id='holds-an-ampersand'),
        pytest.param('tool --password hunter+pass run', 'tool --[REDACTED:secret] run', id='holds-a-plus'),
        pytest.param('tool --password hunter?pass run', 'tool --[REDACTED:secret] run', id='holds-a-question-mark'),
        pytest.param('tool --password hunter:pass run', 'tool --[REDACTED:secret] run', id='holds-a-colon'),
        pytest.param('{"c": "mysql --password \\"hunter pass 42\\" db"}', '{"c": "mysql --[REDACTED:secret] db"}', id='escaped-value-of-many-words'),
        pytest.param("sh -c 'x --password \\'hunter pass\\' y'", "sh -c 'x --[REDACTED:secret] y'", id='escaped-single-quotes'),
        pytest.param('tool --password \\$hunter4242 x', 'tool --[REDACTED:secret] x', id='escaped-dollar'),
        pytest.param('["--password", "correct_horse_battery", "x"]', '["--[REDACTED:secret], "x"]', id='list-value-of-many-words'),
        pytest.param('["--password", "correct_horse_token", "x"]', '["--[REDACTED:secret], "x"]', id='list-value-named-token'),
        pytest.param('["--token", "HUNTER_PASS", "x"]', '["--[REDACTED:secret], "x"]', id='list-value-in-capitals'),
        pytest.param('["--max-token", "4096hunter", "x"]', '["--max-[REDACTED:secret], "x"]', id='list-long-count'),
        pytest.param('tool --password\\\n  hunter22 run', 'tool --[REDACTED:secret] run', id='next-line-without-a-blank'),
        pytest.param('tool --password "%hunter%4242" x', 'tool --[REDACTED:secret] x', id='quoted-percent-word'),
        pytest.param("tool --password '{{hunter4242' x", 'tool --[REDACTED:secret] x', id='quoted-open-template'),
        pytest.param("tool --password '<hunter>4242' x", 'tool --[REDACTED:secret] x', id='quoted-tag-and-rest'),
        pytest.param('tool --password "$5hunter" x', 'tool --[REDACTED:secret] x', id='double-quoted-positional-and-rest'),
        pytest.param('tool --password ")hunter" x', 'tool --[REDACTED:secret] x', id='quoted-bracket'),
        pytest.param('tool --password "+hunter" x', 'tool --[REDACTED:secret] x', id='quoted-plus'),
        pytest.param('tool --password " hunter pass" x', 'tool --[REDACTED:secret] x', id='quoted-blank'),
        pytest.param('tool --password " .hunter" x', 'tool --[REDACTED:secret] x', id='quoted-stop'),
        pytest.param('tool --password " hunter"; x', 'tool --[REDACTED:secret]; x', id='quoted-before-a-semicolon'),
        pytest.param('tool --password " hunter"', 'tool --[REDACTED:secret]', id='quoted-at-the-end'),
        pytest.param('tool --max-password hunter4242 x', 'tool --max-[REDACTED:secret] x', id='maximum-of-a-password'),
        pytest.param('tool --max-token 4096hunter x', 'tool --max-[REDACTED:secret] x', id='count-and-letters'),
        pytest.param('tool --max-token 4096.hunter x', 'tool --max-[REDACTED:secret] x', id='count-and-a-word'),
        pytest.param('tool --max-token 123456789 x', 'tool --max-[REDACTED:secret] x', id='count-too-long'),
        pytest.param('tool --token 4096 x', 'tool --[REDACTED:secret] x', id='no-count'),
        pytest.param('tool --node-token hunter42 x', 'tool --node-[REDACTED:secret] x', id='name-starts-with-no'),
        pytest.param('tool --notify-token hunter42 x', 'tool --notify-[REDACTED:secret] x', id='name-holds-not'),
        pytest.param('tool --maxim-token 4096 x', 'tool --maxim-[REDACTED:secret] x', id='name-starts-with-max'),
        pytest.param('tool --client-secret id=hunter42 x', 'tool --client-[REDACTED:secret] x', id='other-secret-with-an-id'),
        pytest.param('tool --a-b-c-d-e-f-token hunter42 x', 'tool --a-b-c-d-e-f-[REDACTED:secret] x', id='seven-word-prefix'),
        pytest.param('"x --password \\"hunter a\\" --user \\"bob\\" y"', '"x --[REDACTED:secret] --user \\"bob\\" y"', id='two-escaped-values'),
        pytest.param('x --password " hunter", y', 'x --[REDACTED:secret], y', id='quoted-before-a-comma'),
        pytest.param('x --password " hunter") y', 'x --[REDACTED:secret] y', id='quoted-before-a-bracket'),
        pytest.param('x --password " hunter"] y', 'x --[REDACTED:secret] y', id='quoted-before-a-square-bracket'),
        pytest.param('x --password " hunter"} y', 'x --[REDACTED:secret] y', id='quoted-before-a-brace'),
        pytest.param('tool --password "hunter"x y', 'tool --[REDACTED:secret] y', id='quoted-word-and-rest'),
        pytest.param("tool --password 'hunter'x y", 'tool --[REDACTED:secret] y', id='single-quoted-word-and-rest'),
        pytest.param('{"c": "x --password \\"hunter a\\" --note \\"b, c d\\" e"}', '{"c": "x --[REDACTED:secret] --note \\"b, c d\\" e"}', id='escaped-value-then-others'),
        pytest.param('sh -c "x --password \\"hunter', 'sh -c "x --[REDACTED:secret]', id='escaped-quote-never-closed'),
        pytest.param('tool --token %T2%x9 y', 'tool --[REDACTED:secret] y', id='percent-word-and-rest'),
        pytest.param('tool --password "{{a}42}}" x', 'tool --[REDACTED:secret] x', id='quoted-template-and-brace'),
        pytest.param("tool --password '$hunter' x", 'tool --[REDACTED:secret] x', id='single-quoted-variable'),
        pytest.param("sh -c 'x --password \\'$hunter\\' y'", "sh -c 'x --[REDACTED:secret] y'", id='escaped-single-quoted-variable'),
        pytest.param('tool --password \\$HUNTER!x y', 'tool --[REDACTED:secret] y', id='escaped-dollar-and-sign'),
        pytest.param('tool --max-token 4096=x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-3d'),
        pytest.param('tool --max-token 4096!x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-21'),
        pytest.param('tool --max-token 4096@x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-40'),
        pytest.param('tool --max-token 4096#x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-23'),
        pytest.param('tool --max-token 4096$x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-24'),
        pytest.param('tool --max-token 4096%x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-25'),
        pytest.param('tool --max-token 4096^x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-5e'),
        pytest.param('tool --max-token 4096&x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-26'),
        pytest.param('tool --max-token 4096+x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-2b'),
        pytest.param('tool --max-token 4096-x y', 'tool --max-[REDACTED:secret] y', id='count-and-sign-2d'),
        pytest.param('["--password", " hunter pass", "x"]', '["--[REDACTED:secret], "x"]', id='list-value-starts-with-a-blank'),
        pytest.param('["--password", "<hunter>42>", "x"]', '["--[REDACTED:secret], "x"]', id='list-tag-and-rest'),
        pytest.param('["--password", "$(a)42)", "x"]', '["--[REDACTED:secret], "x"]', id='list-command-and-rest'),
        pytest.param('["--password", "${a}42}", "x"]', '["--[REDACTED:secret], "x"]', id='list-variable-and-rest'),
        pytest.param('["--password", "{{a}42}}", "x"]', '["--[REDACTED:secret], "x"]', id='list-template-and-rest'),
        pytest.param('["--token"\t, "hunter", "x"]', '["--[REDACTED:secret], "x"]', id='list-tab-before-the-comma'),
    ],
)
def test_secret_rule_reads_the_value_of_a_command_flag(text: str, redacted: str) -> None:
    """A flag and its value are two words of a command, with no sign between them.

    Proofs: red_proofs.toml#policy-secret-rule-reads-flags, #policy-flag-value-in-an-argument-list,
    #policy-flag-value-may-be-single-quoted, #policy-flag-value-may-be-long,
    #policy-flag-value-may-follow-a-line-break, #policy-flag-value-in-escaped-quotes,
    #policy-flag-prefix-has-many-words, #policy-argument-list-reads-both-quotes,
    #policy-argument-list-may-break-the-line, #policy-quoted-flag-value-may-start-with-a-delimiter,
    #policy-flag-value-in-escaped-quotes-has-many-words, #policy-flag-reference-is-the-whole-value,
    #policy-flag-count-ends-the-word,
    #policy-flag-value-may-hold-a-symbol.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("run tool --password --user bob", id="flag-then-flag"),
        pytest.param("tool [--password] [--token]", id="usage-without-value"),
        pytest.param("tool --token <token> --secret [value]", id="placeholder"),
        pytest.param('tool --password $DB_PASS --token "${TOKEN}" --secret $(cat f)', id="shell-variable"),
        pytest.param("the --password option and the --token flag are read", id="flag-in-prose"),
        pytest.param("--password is required, --token or --secret must be set", id="flags-in-prose"),
        pytest.param("docker build --secret id=npm,src=.npmrc .", id="docker-secret-mount"),
        pytest.param("tool --password-file /run/pw --token-count 5", id="other-flags"),
        pytest.param("the password hunterpass was typed", id="no-flag"),
        pytest.param("token -> user, then token \u2192 session", id="arrow-in-prose"),
        pytest.param("password != other.password", id="not-equal"),
        pytest.param('The --token was removed and --password not required, use --secret here', id='plain-word-after-a-flag'),
        pytest.param('--password string   Password for the registry\n--token      Authentication token to use', id='option-table'),
        pytest.param('usage: tool --token TOKEN --password PASSWORD', id='usage-metavar'),
        pytest.param('how do I use the --token option? pass --token this:', id='flag-ends-a-question'),
        pytest.param('tool --token | jq x2; tool --token > out2; tool --token && run2', id='flag-before-a-pipe'),
        pytest.param('pg_dump --no-password mydb1; adduser --disabled-password appuser1', id='flag-that-turns-off'),
        pytest.param('tool --max-token 4096 run', id='flag-of-a-count'),
        pytest.param('tool --password "$1" --token $1 --secret $@ x', id='positional-variable'),
        pytest.param('tool --secret %SECRET% x', id='windows-variable'),
        pytest.param('tool --password `cat f` run', id='command-substitution'),
        pytest.param('deploy --token "{{ .Values.token2 }}"', id='template'),
        pytest.param('tool --token "<your token2>" run', id='quoted-placeholder'),
        pytest.param('docker build --secret type=file,id=npm,src=.npmrc .', id='docker-secret-type'),
        pytest.param('["--token", "<token>", "--password", "$(PW)", "--secret", "${S}"]', id='list-placeholder'),
        pytest.param('["--token", "--user"]', id='list-next-flag'),
        pytest.param('["--token", "", "x"]', id='list-empty-value'),
        pytest.param('{"flag": "--token", "user": "bob"}', id='list-next-key'),
        pytest.param('@click.option("--api-key", "api_key", help="x")', id='option-declaration'),
        pytest.param('{"cmd": "run --token ", "k0": "v0", "k1": "v1", "k2": "v2", "k3": "v3", "k4": "v4", "k5": "v5"}', id='string-that-ends-in-a-flag'),
        pytest.param('x = "--token " + name; y = ["--token ", "b"]', id='string-concatenation'),
        pytest.param('--token \u2192 user session', id='arrow-after-a-flag'),
        pytest.param('the x-api-key header2 is sent', id='header-name'),
        pytest.param('a pre--token step2', id='dashes-inside-a-word'),
        pytest.param('TOKEN ?=\nREGISTRY ?= ghcr.io/acme', id='empty-conditional'),
        pytest.param('token += 1', id='increment'),
        pytest.param('token\uff1a\u7528\u4e8e\u8bbf\u95ee\u63a5\u53e3\u7684\u51ed\u8bc1\u3002\u8bf7\u751f\u6210\uff0c\u7136\u540e', id='chinese-sentence'),
        pytest.param('token <- user', id='left-arrow-in-prose'),
        pytest.param('"--token " + t + " --user "', id='concatenated-plus'),
        pytest.param('"--token "+t+" --user "', id='concatenated-plus-without-blanks'),
        pytest.param('"--token ".$t." --user "', id='concatenated-stop'),
        pytest.param('"--token " || t || " --user "', id='concatenated-bars'),
        pytest.param('"--token " & t & " --user "', id='concatenated-ampersand'),
        pytest.param('"--token " .. t .. " --user "', id='concatenated-two-stops'),
        pytest.param('"--token " <> t <> " --user "', id='concatenated-diamond'),
        pytest.param('"--token ", t, " --user "', id='concatenated-comma'),
        pytest.param('"--token " % t % " --user "', id='concatenated-percent'),
        pytest.param('cmd = "tool --token " + (load(path, v) or ask(text)) + " --region " + region', id='concatenated-calls'),
        pytest.param("cmd = 'tool --password ' + pw + ' --host ' + h", id='concatenated-single-quotes'),
        pytest.param('password\uff1a\u8bf7\u8f93\u51658\u4f4d\u4ee5\u4e0a\u5bc6\u7801\uff0c\u5305\u542b\u5b57\u6bcd\u3002', id='chinese-clause-with-a-digit'),
        pytest.param('token\uff1a\uff08\u53ef\u9009\uff09\u7528\u4e8e\u8bbf\u95ee\u63a5\u53e3\uff0c\u7136\u540e', id='chinese-remark'),
        pytest.param('token\uff1a\n  \u7528\u4e8e\u8bbf\u95ee\u63a5\u53e3\uff0c\u7136\u540e', id='chinese-next-line'),
        pytest.param('token\uff1a\u3000\u7528\u4e8e\u8bbf\u95ee\u63a5\u53e3\uff0c\u7136\u540e', id='chinese-after-a-wide-blank'),
        pytest.param('token\uff1a\u3053\u308c\u306f\u30c8\u30fc\u30af\u30f3\u3067\u3059', id='japanese'),
        pytest.param('token\uff1a\ud1a0\ud070\uc740 \uc774\uac83', id='korean'),
        pytest.param('token\uff1a\u3010\u5fc5\u586b\u3011\u7528\u4e8e', id='lenticular-bracket'),
        pytest.param('ifdef X\n  TOKEN ?=\n  REGISTRY ?= ghcr.io/acme\nendif', id='empty-indented-conditional'),
        pytest.param('token += 100 x', id='increment-in-prose'),
        pytest.param('["--token", "$TOKEN", "x"]', id='list-variable'),
        pytest.param('["--token", "$$TOKEN", "x"]', id='list-make-variable'),
        pytest.param('["--token", "{{ .Values.token }}", "x"]', id='list-template'),
        pytest.param('["--token", "%TOKEN%", "x"]', id='list-windows-variable'),
        pytest.param('["--token", "$1", "x"]', id='list-positional'),
        pytest.param('["--token", "%~1", "x"]', id='list-batch-positional'),
        pytest.param('["--token", "$@", "x"]', id='list-all-arguments'),
        pytest.param('["--secret", "id=npm", "x"]', id='list-mount'),
        pytest.param('["--max-token", "4096", "x"]', id='list-count'),
        pytest.param('say "use --token", "then restart it" end', id='list-dashes-inside-a-text'),
        pytest.param('how do I combine --token + --tenant in one call?', id='plus-between-flags'),
        pytest.param('is it --token != --password here', id='not-equal-between-flags'),
        pytest.param('why does --token @ fail?', id='at-sign-alone'),
        pytest.param('recall serve --token  # read it from the environment', id='comment-after-a-flag'),
        pytest.param('it is --token +', id='sign-ends-the-text'),
        pytest.param('Run it with `--max-token 4096` here.', id='count-in-code'),
        pytest.param('Set --max-token 4096.', id='count-ends-a-sentence'),
        pytest.param('(--max-token 4096) here', id='count-in-brackets'),
        pytest.param('--max-token 1048576 x', id='count-of-seven-digits'),
        pytest.param('--max_token 4096 x', id='count-after-an-underscore'),
        pytest.param('--maxToken 4096 x', id='count-in-camel-case'),
        pytest.param('-MaxToken 4096 x', id='count-in-title-case'),
        pytest.param('--llm-max-token 4096 x', id='count-after-a-prefix'),
        pytest.param('--min-token 4096 x', id='count-minimum'),
        pytest.param('docker build --secret "id=npm,src=.npmrc" .', id='mount-quoted'),
        pytest.param("docker build --secret 'type=file,id=npm' .", id='mount-single-quoted'),
        pytest.param('docker x --secret id=a1 app', id='mount-id'),
        pytest.param('docker x --secret type=a1 app', id='mount-type'),
        pytest.param('docker x --secret src=a1 app', id='mount-src'),
        pytest.param('docker x --secret source=a1 app', id='mount-source'),
        pytest.param('docker x --secret target=a1 app', id='mount-target'),
        pytest.param('docker x --secret env=a1 app', id='mount-env'),
        pytest.param('docker x --secret uid=a1 app', id='mount-uid'),
        pytest.param('docker x --secret gid=a1 app', id='mount-gid'),
        pytest.param('docker x --secret mode=a1 app', id='mount-mode'),
        pytest.param('tool --no-password db1', id='off-no'),
        pytest.param('tool --without-password db1', id='off-without'),
        pytest.param('tool --disable-password db1', id='off-disable'),
        pytest.param('tool --disabled-password db1', id='off-disabled'),
        pytest.param('tool --skip-password db1', id='off-skip'),
        pytest.param('tool --ask-password db1', id='off-ask'),
        pytest.param('tool --prompt-password db1', id='off-prompt'),
        pytest.param('tool --show-password db1', id='off-show'),
        pytest.param('app --no_password db1', id='off-after-an-underscore'),
        pytest.param('Connect-X -NoPassword db1', id='off-in-title-case'),
        pytest.param('app --mysql-no-password db1', id='off-after-a-prefix'),
        pytest.param('gh auth login --with-token 2>/dev/null', id='redirected-output'),
        pytest.param('tool --password 0<pw1', id='redirected-input'),
        pytest.param('call app.cmd --password %1 --port 80', id='batch-variable'),
        pytest.param('call app.cmd --password "%~1" --port 80', id='batch-variable-quoted'),
        pytest.param('\ttool --token $$TOKEN1 x', id='make-variable'),
        pytest.param('cat <<E\ntool --token \\$TOKEN x', id='escaped-variable'),
        pytest.param('tool --token %TOKEN2% x', id='windows-variable-with-a-digit'),
        pytest.param('tool --token {{token2}} x', id='template-with-a-digit'),
        pytest.param('x = `--token $1`', id='variable-in-code'),
        pytest.param('(--token $1)', id='variable-in-brackets'),
        pytest.param('tool --token (a1)', id='bracket-after-a-flag'),
        pytest.param('tool --password - a1', id='dash-after-a-flag'),
        pytest.param('  TOKEN ?=\n  app.name := x', id='empty-conditional-then-dotted'),
        pytest.param('  TOKEN ?=\n  app-name += x', id='empty-conditional-then-hyphen'),
        pytest.param('  TOKEN ?=\n  APP\t= x', id='empty-conditional-then-tab'),
        pytest.param('token\uff1a\u8bf7\u8f93\u5165 abcdefg12 \u683c\u5f0f', id='chinese-then-a-word'),
        pytest.param('token\uff1a\u8bf7\u8f93\u5165\uff0cabcdefg12', id='chinese-clause-then-a-word'),
        pytest.param('token\uff1a\u8bf7\u7528abcdefghij', id='chinese-and-letters'),
        pytest.param('"--token ".$t1." --user "', id='concatenated-with-a-digit'),
        pytest.param("'--token '.$t1.' --user '", id='concatenated-with-a-digit-single'),
        pytest.param('use --token or,v2', id='word-comma-digit'),
        pytest.param('use --token or;v2', id='word-semicolon-digit'),
        pytest.param('is it --token this?,x', id='question-then-a-comma'),
        pytest.param('pass --token this:;x', id='colon-then-a-semicolon'),
        pytest.param('--token internationalization,internationalization', id='two-long-words'),
        pytest.param('--token internationalization;internationalization', id='two-long-words-semicolon'),
        pytest.param('"--token "&t&" x"', id='joined-ampersand'),
        pytest.param('"--token "|t|" x"', id='joined-bar'),
        pytest.param('"--token "<t<" x"', id='joined-less'),
        pytest.param('"--token ">t>" x"', id='joined-more'),
        pytest.param('"--token ",t," x"', id='joined-comma'),
        pytest.param('f("--token ";x = "a b"', id='string-then-3b'),
        pytest.param('f("--token ":x = "a b"', id='string-then-3a'),
        pytest.param('f("--token ")x = "a b"', id='string-then-29'),
        pytest.param('f("--token "]x = "a b"', id='string-then-5d'),
        pytest.param('f("--token "}x = "a b"', id='string-then-7d'),
        pytest.param('f("--token "&x = "a b"', id='string-then-26'),
        pytest.param('f("--token "|x = "a b"', id='string-then-7c'),
        pytest.param('f("--token "%x = "a b"', id='string-then-25'),
        pytest.param('f("--token "<x = "a b"', id='string-then-3c'),
        pytest.param('f("--token ">x = "a b"', id='string-then-3e'),
        pytest.param('f("--token ".x = "a b"', id='string-then-2e'),
        pytest.param('f("--token "+x = "a b"', id='string-then-2b'),
        pytest.param('f("--token ",x = "a b"', id='string-then-2c'),
        pytest.param('x = "--token "\\\n  "b"', id='string-then-a-continuation'),
        pytest.param('x "--token ""b c"', id='string-then-a-string'),
        pytest.param('x "--token "\'b c\'', id='string-then-a-single-quoted-one'),
        pytest.param('x = "--token "\ny=" b"', id='string-then-the-next-line'),
        pytest.param('"--token "+" x"', id='string-plus-string'),
        pytest.param('"--token "%f(t)%" x"', id='joined-percent'),
        pytest.param('use --token or the v2 format', id='word-then-a-digit'),
        pytest.param("tool --password '%T2%' x", id='quoted-windows-variable'),
        pytest.param("tool --password '<your token2>' x", id='quoted-placeholder-single'),
        pytest.param('["--token", "${TOK}", "x"]', id='list-braces'),
        pytest.param('app --mysql_no_password db1', id='off-with-underscores'),
        pytest.param('app --llm_max_token 4096 x', id='count-with-underscores'),
        pytest.param('{"c": "tool --token \\"\\" db1"}', id='escaped-empty-value'),
        pytest.param('"echo \\"run --token \\" x1 \\"y\\""', id='escaped-closing-quote'),
        pytest.param('call app.cmd --password %* x', id='batch-all'),
        pytest.param('call app.cmd --password %~1 x', id='batch-modifier'),
        pytest.param('["--token", "$*", "x"]', id='list-shell-2a'),
        pytest.param('["--token", "$#", "x"]', id='list-shell-23'),
        pytest.param('["--token", "$?", "x"]', id='list-shell-3f'),
        pytest.param('["--token", "$!", "x"]', id='list-shell-21'),
        pytest.param('["--token", "$12", "x"]', id='list-two-digits'),
        pytest.param('["--token", "$_T", "x"]', id='list-underscore'),
        pytest.param('x --token $12 y', id='two-digit-positional'),
        pytest.param('tool --token -a1', id='after-a-flag-2d'),
        pytest.param('tool --token \u2192a1', id='after-a-flag-2192'),
        pytest.param('tool --token [a1', id='after-a-flag-5b'),
        pytest.param('tool --token {a1', id='after-a-flag-7b'),
        pytest.param('tool --token <a1', id='after-a-flag-3c'),
        pytest.param('tool --token |a1', id='after-a-flag-7c'),
        pytest.param('tool --token &a1', id='after-a-flag-26'),
        pytest.param('tool --token >a1', id='after-a-flag-3e'),
        pytest.param('tool --token )a1', id='after-a-flag-29'),
        pytest.param('tool --token ]a1', id='after-a-flag-5d'),
        pytest.param('is --token # valid?', id='lone-23'),
        pytest.param('is --token ! valid?', id='lone-21'),
        pytest.param('is --token @ valid?', id='lone-40'),
        pytest.param('is --token $ valid?', id='lone-24'),
        pytest.param('is --token % valid?', id='lone-25'),
        pytest.param('is --token ^ valid?', id='lone-5e'),
        pytest.param('is --token + valid?', id='lone-2b'),
        pytest.param('is --token & valid?', id='lone-26'),
        pytest.param('tool --token += 1', id='increment-after-a-flag'),
        pytest.param('tool --token ?=', id='empty-conditional-after-a-flag'),
        pytest.param('tool --token $TOKEN/x1 y', id='variable-path-plain'),
        pytest.param('tool --token $_t/x1 y', id='variable-path-underscore'),
        pytest.param('tool --token ${T}/x1 y', id='variable-path-braces'),
        pytest.param('tool --token $(c)/x1 y', id='variable-path-command'),
        pytest.param('tool --token $$TOKEN/x1 y', id='variable-path-make'),
        pytest.param('tool --token "$TOKEN/x1" y', id='variable-path-quoted'),
        pytest.param('sh -c "tool --token \\"$TOKEN/x1\\" y"', id='variable-path-escaped-quotes'),
        pytest.param('tool --token \\$_T2 x', id='escaped-variable-underscore'),
        pytest.param('tool --token \\$T_K2 x', id='escaped-variable-with-a-digit'),
        pytest.param('sh "tool --token \\$TOKEN2"', id='escaped-variable-in-quotes'),
        pytest.param("sh 'tool --token \\$TOKEN2'", id='escaped-variable-in-single-quotes'),
        pytest.param('sh \\"tool --token \\$TOKEN2\\"', id='escaped-variable-in-escaped-quotes'),
        pytest.param('tool --token %T2%, x', id='windows-variable-then-a-comma'),
        pytest.param('tool --token %T2%; x', id='windows-variable-then-a-semicolon'),
        pytest.param('tool --token %T2%" x', id='windows-variable-then-a-quote'),
        pytest.param("tool --token %T2%' x", id='windows-variable-then-a-single-quote'),
        pytest.param('tool --token %T2%\\" x', id='windows-variable-then-an-escaped-quote'),
        pytest.param('app --my-sql-no-password db1', id='off-after-two-words'),
        pytest.param('app --mysql_no-password db1', id='off-after-a-word-and-underscore'),
        pytest.param('app --my-llm-max-token 4096 x', id='count-after-two-words'),
        pytest.param('app --llm_max-token 4096 x', id='count-after-a-word-and-underscore'),
        pytest.param('app --max-new-id-token 4096 x', id='count-of-two-words'),
        pytest.param('app --max-token\t4096 x', id='count-after-a-tab'),
        pytest.param("['--max-token' , '4096', 'x']", id='list-count-single-quotes'),
        pytest.param('["--max-token"\t, "4096", "x"]', id='list-count-tab'),
        pytest.param('docker x --secret\tid=a1 app', id='mount-after-a-tab'),
        pytest.param("['--secret' , 'id=npm', 'x']", id='list-mount-single-quotes'),
        pytest.param('["--secret"\t, "id=npm", "x"]', id='list-mount-tab'),
        pytest.param('tool --password\\\nhunter22 x', id='joined-by-a-line-break'),
    ],
)
def test_secret_rule_takes_no_prose_for_a_flag_or_separator(text: str) -> None:
    """A redaction cannot be undone, so text that names a flag and holds no value stays.

    Proofs: red_proofs.toml#policy-flag-needs-a-value, #policy-flag-value-is-no-variable,
    #policy-flag-value-is-no-placeholder, #policy-arrow-needs-a-token-shaped-value, #policy-flag-starts-at-a-word,
    #policy-flag-that-turns-off-has-no-value, #policy-flag-of-a-count-has-no-value,
    #policy-docker-secret-names-a-mount, #policy-closing-quote-opens-no-value,
    #policy-argument-list-keeps-placeholders, #policy-argument-list-keeps-the-next-key,
    #policy-empty-assignment-keeps-the-next-line, #policy-increment-is-no-value,
    #policy-full-width-colon-keeps-a-sentence, #policy-joined-strings-hold-no-value,
    #policy-flag-in-a-quoted-sentence, #policy-argument-list-declares-an-option,
    #policy-flag-before-a-lone-sign, #policy-empty-assignment-keeps-an-indented-setting,
    #policy-flag-before-a-redirection,
    #policy-flag-that-turns-off-in-capitals.
    """
    assert _redact("secret", text) == text


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param('password: |\n  correct horse battery\nuser: bob', '[REDACTED:secret]\nuser: bob', id='passphrase'),
        pytest.param('password: |\n  first\n  second one\nuser: bob', '[REDACTED:secret]\nuser: bob', id='two-lines'),
        pytest.param('secret_key: |\n  first\n\n  second\nuser: bob', '[REDACTED:secret]\nuser: bob', id='blank-line-inside'),
        pytest.param('password: |\n\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='blank-line-first'),
        pytest.param('password: | # note\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='comment-after-the-mark'),
        pytest.param('password: |2-\n    hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='indent-digit'),
        pytest.param('password: |+\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='keep-sign'),
        pytest.param('password: |\r\n  hunter pass\r\nuser: bob', '[REDACTED:secret]\r\nuser: bob', id='crlf'),
        pytest.param('  "db_password": |\n    hunter pass\n  user: bob', '  "[REDACTED:secret]\n  user: bob', id='quoted-label'),
        pytest.param('- password: |\n    hunter pass\n  user: bob', '- [REDACTED:secret]\n  user: bob', id='list-item'),
        pytest.param('+password: |\n+  hunter pass\n+user: bob', '+[REDACTED:secret]\n+user: bob', id='added-in-a-diff'),
        pytest.param('-password: |\n-  hunter pass\n-user: bob', '-[REDACTED:secret]\n-user: bob', id='removed-in-a-diff'),
        pytest.param('password: |\n  |hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='line-starts-with-a-bar'),
        pytest.param('password: |\n  hunter pass', '[REDACTED:secret]', id='text-ends-in-the-block'),
        pytest.param('+  token: |\n     hunter pass\n   replicas: 3\n   image: x\n@@', '+  [REDACTED:secret]\n   replicas: 3\n   image: x\n@@', id='added-to-a-context'),
        pytest.param(' spec:\n   token: |\n-    hunter pass\n+    other pass\n   image: x\n', ' spec:\n   [REDACTED:secret]\n   image: x\n', id='changed-in-a-diff'),
        pytest.param(' password: |\n-  old hunter\n+  new hunter\n user: bob', ' [REDACTED:secret]\n user: bob', id='changed-at-the-first-column'),
        pytest.param('+password: |\n+  hunter pass\n-  other pass\n+  tail pass\n user', '+[REDACTED:secret]\n user', id='added-then-removed'),
        pytest.param('+password: |\n+  hunter pass\n context words\n+user: bob', '+[REDACTED:secret]\n context words\n+user: bob', id='diff-ends-at-a-context-line'),
        pytest.param('-  - password: |\n-      hunter x\n-  - user: b', '-  - [REDACTED:secret]\n-  - user: b', id='removed-list-item'),
        pytest.param('+ password: |\n    hunter pass\n  user: bob', '+ [REDACTED:secret]\n  user: bob', id='plus-list-item'),
        pytest.param('* password: |\n    hunter pass\n  user: bob', '* [REDACTED:secret]\n  user: bob', id='star-list-item'),
        pytest.param('12. password: |\n      hunter pass\n    user: bob', '12. [REDACTED:secret]\n    user: bob', id='numbered-list-item'),
        pytest.param('1) password: |\n     hunter pass\n   user: bob', '1) [REDACTED:secret]\n   user: bob', id='bracket-list-item'),
        pytest.param('**password**: |\n  hunter pass\nuser: bob', '**[REDACTED:secret]\nuser: bob', id='bold'),
        pytest.param('**password:** |\n  hunter pass\nuser: bob', '**[REDACTED:secret]\nuser: bob', id='bold-colon'),
        pytest.param('__password__: |\n  hunter pass\nuser: bob', '__[REDACTED:secret]\nuser: bob', id='underscores'),
        pytest.param('`password`: |\n  hunter pass\nuser: bob', '`[REDACTED:secret]\nuser: bob', id='code'),
        pytest.param('<b>password</b>: |\n  hunter pass\nuser: bob', '<b>[REDACTED:secret]\nuser: bob', id='html'),
        pytest.param("'password': |\n  hunter pass\nuser: bob", "'[REDACTED:secret]\nuser: bob", id='single-quoted'),
        pytest.param('> password: |\n>   hunter pass\n>\n>   more pass\n> user: bob', '> [REDACTED:secret]\n> user: bob', id='quoted-passage'),
        pytest.param('> password: |\n>   hunter pass\n      plain words', '> [REDACTED:secret]\n      plain words', id='passage-ends'),
        pytest.param('# password: |\n#   hunter pass\n# user: bob', '# [REDACTED:secret]\n# user: bob', id='commented'),
        pytest.param(' # password: |\n+#   hunter pass\n # user: bob', ' # [REDACTED:secret]\n # user: bob', id='commented-in-a-diff'),
        pytest.param('password: !!str |\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='tag'),
        pytest.param('password: &a |\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='anchor'),
        pytest.param('password: !!str &a |\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='tag-and-anchor'),
        pytest.param('password : |\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='blank-before-the-colon'),
        pytest.param('password:\t |\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='blanks-before-the-mark'),
        pytest.param('password: | \n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='blank-after-the-mark'),
        pytest.param('password: |\n\thunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='tab-indent'),
        pytest.param('password: |2\n    hunter pass\n  second\nuser: bob', '[REDACTED:secret]\nuser: bob', id='digit-lets-a-line-stand-left'),
        pytest.param('password: |\n    hunter pass\n  user: bob\n  host: db\nend', '[REDACTED:secret]\n  user: bob\n  host: db\nend', id='ends-left-of-its-first-line'),
        pytest.param('db.password: |\n  hunter pass\nuser: bob', 'db.[REDACTED:secret]\nuser: bob', id='dotted-name'),
        pytest.param('env/npm-token: |\n  hunter pass\nuser: bob', 'env/npm-[REDACTED:secret]\nuser: bob', id='name-with-a-path'),
        pytest.param('db password: |\n  hunter pass\nuser: bob', 'db [REDACTED:secret]\nuser: bob', id='name-of-two-words'),
        pytest.param('password: |\n  hunter pass\ntoken: |\n  other pass\nuser: bob', '[REDACTED:secret]\n[REDACTED:secret]\nuser: bob', id='two-blocks'),
        pytest.param('description: |\n  words\npassword: |\n  hunter pass\nuser: bob', 'description: |\n  words\n[REDACTED:secret]\nuser: bob', id='second-of-two-names'),
        pytest.param('password:\t|\t# note\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='tabs-around-the-mark'),
        pytest.param('password: |\t\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='tab-after-the-mark'),
        pytest.param('password: !!str\t|\n  hunter pass\nuser: bob', '[REDACTED:secret]\nuser: bob', id='tab-after-a-tag'),
        pytest.param('> > password: |\n> >   hunter pass\n> > user: bob', '> > [REDACTED:secret]\n> > user: bob', id='twice-quoted-passage'),
        pytest.param('>\t> password: |\n>\t>   hunter pass\n>\t> user: bob', '>\t> [REDACTED:secret]\n>\t> user: bob', id='twice-quoted-passage-tab'),
        pytest.param('\t\tpassword: |\n\t\t  hunter pass\n\t\tuser: bob', '\t\t[REDACTED:secret]\n\t\tuser: bob', id='two-tabs-before-the-name'),
        pytest.param('<strong>password</strong>: |\n  hunter pass\nuser: bob', '<strong>[REDACTED:secret]\nuser: bob', id='strong'),
        pytest.param('my.db\tpassword: |\n  hunter pass\nuser: bob', 'my.db\t[REDACTED:secret]\nuser: bob', id='dotted-word-before'),
        pytest.param('my-db password: |\n  hunter pass\nuser: bob', 'my-db [REDACTED:secret]\nuser: bob', id='hyphen-word-before'),
        pytest.param('\tpassword: |\n\t  hunter pass\n\tuser: bob', '\t[REDACTED:secret]\n\tuser: bob', id='tab-before-the-name'),
        pytest.param('-\tpassword: |\n\t\t\thunter pass\n\tuser: bob', '-\t[REDACTED:secret]\n\tuser: bob', id='tab-after-the-list-sign'),
        pytest.param('\t# password: |\n\t#   hunter pass\n\t# user: bob', '\t# [REDACTED:secret]\n\t# user: bob', id='passage-after-a-tab'),
    ],
)
def test_secret_rule_hides_a_whole_yaml_block(text: str, redacted: str) -> None:
    """The value goes on until a line that stands left of its first line, as YAML reads it, also in a diff.

    Proofs: red_proofs.toml#policy-yaml-block-value-is-read, #policy-yaml-block-runs-past-a-blank-line,
    #policy-yaml-block-mark-may-have-a-comment, #policy-yaml-block-in-a-diff,
    #policy-yaml-block-may-have-a-tag, #policy-yaml-block-ends-left-of-its-first-line,
    #policy-yaml-block-digit-sets-its-indent, #policy-yaml-block-in-a-quoted-passage,
    #policy-yaml-block-under-a-marked-label, #policy-yaml-block-in-a-list,
    #policy-yaml-block-indents-are-those-of-the-text,
    #policy-yaml-block-stays-in-its-passage.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param('password: |\nuser: bob', '[REDACTED:secret]\nuser: bob', id='empty-block'),
        pytest.param('password: |\n\nuser: bob', '[REDACTED:secret]\n\nuser: bob', id='empty-block-and-blank-line'),
        pytest.param('| Name | Password: |\n|------|------|\n| bob | x |', '| Name | [REDACTED:secret]\n|------|------|\n| bob | x |', id='table-cell'),
        pytest.param('password: | next words', '[REDACTED:secret] next words', id='no-line-end'),
        pytest.param('description: |\n  a long text\nuser: bob', 'description: |\n  a long text\nuser: bob', id='other-name'),
        pytest.param('monkey: |\n  a long text\nuser: bob', 'monkey: |\n  a long text\nuser: bob', id='name-that-only-ends-alike'),
        pytest.param('Set the token: |\n\n    kubectl get pods\n\n1. Next', 'Set the [REDACTED:secret]\n\n    kubectl get pods\n\n1. Next', id='sentence-before-a-listing'),
        pytest.param('1. Paste the password: >\n   Then open the board.\n2. Done', '1. Paste the [REDACTED:secret]\n   Then open the board.\n2. Done', id='numbered-sentence'),
        pytest.param('| Field | Token: |\n\n    an indented line\nend', '| Field | [REDACTED:secret]\n\n    an indented line\nend', id='table-cell-before-a-listing'),
        pytest.param('+ env:\n+  token: |\n+  user: bob\n', '+ env:\n+  [REDACTED:secret]\n+  user: bob\n', id='empty-block-in-a-diff'),
        pytest.param('- Token: |\n-   buy milk\n-   call Bob\n- end', '- [REDACTED:secret]\n-   buy milk\n-   call Bob\n- end', id='bullets-with-wide-blanks'),
        pytest.param('- db token: |\n-   buy milk\n- end', '- db [REDACTED:secret]\n-   buy milk\n- end', id='bullets-after-two-words'),
        pytest.param('- password: |\n  user: bob', '- [REDACTED:secret]\n  user: bob', id='empty-block-of-a-list-item'),
        pytest.param('* password: |\n  user: bob', '* [REDACTED:secret]\n  user: bob', id='empty-block-of-a-star-item'),
        pytest.param('1. password: |\n   user: bob', '1. [REDACTED:secret]\n   user: bob', id='empty-block-of-a-numbered-item'),
        pytest.param('1) password: |\n   user: bob', '1) [REDACTED:secret]\n   user: bob', id='empty-block-of-a-bracket-item'),
    ],
)
def test_secret_rule_keeps_the_words_beside_a_yaml_block(text: str, redacted: str) -> None:
    """An empty block, the cell of a table and a sentence hold no value, so the words after them stay.

    Proofs: red_proofs.toml#policy-yaml-block-ends-at-its-indent, #policy-yaml-block-starts-at-a-key.
    """
    assert _redact("secret", text) == redacted


@pytest.mark.parametrize(
    ("stored", "version"),
    [
        pytest.param("passwd=hunter22", 2, id="passwd=hunter22"),
        pytest.param("password=,hunter22", 2, id="password=,hunter22"),
        pytest.param("token=;hunter22", 2, id="token=;hunter22"),
        pytest.param("token=secret=", 2, id="token=secret="),
        pytest.param("**token:** hunter22", 3, id="marked-label"),
        pytest.param("accessToken=hunter22", 4, id="camel-case-name"),
        pytest.param(LIVE["a GitHub token"], 5, id="bare-token"),
        pytest.param("--password hunter22", 6, id="flag"),
    ],
)
def test_text_stored_under_an_older_rules_version_is_redacted_again(
    tmp_path, monkeypatch: pytest.MonkeyPatch, stored: str, version: int
) -> None:
    """An unchanged file indexed while the secret rule missed a shape is not reused with that text.

    Proofs: red_proofs.toml#policy-rules-version-covers-the-wider-secret-rule,
    #policy-rules-version-covers-label-markup, #policy-rules-version-covers-the-wider-names,
    #policy-rules-version-covers-bare-tokens, #policy-rules-version-covers-separators.
    """
    from recall.lite.store import LiteStore

    root = tmp_path / "corpus"
    (root / "finance").mkdir(parents=True)
    (root / "finance" / "budget.md").write_text(f"contact {stored}", encoding="utf-8")
    store = LiteStore(tmp_path / "store" / "memory.db", dim=64, tenant="tenant")

    def index() -> IndexStats:
        return Indexer(
            store,
            HashingEmbedder(dim=64),
            security_policy=_policy(),
            security_context=AccessContext("alice", "tenant", clearance="confidential"),
        ).index_path(root)

    with monkeypatch.context() as older:
        older.setitem(security_policy._REDACTIONS, "secret", lambda text: iter(()))
        older.setattr(security_policy, "_REDACTION_RULES_VERSION", version)
        index()
    assert any(stored in chunk.text for chunk in store.iter_chunks())
    index()
    assert [chunk.text for chunk in store.iter_chunks() if stored in chunk.text] == []


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("to a.b+c@x.example.com, ok", "to [REDACTED:email], ok", id="dotted-local-part"),
        pytest.param("see ..a@b.com now", "see ..[REDACTED:email] now", id="run-starts-with-dots"),
        pytest.param("a@b.com-x@y.com", "[REDACTED:email]", id="address-starts-where-one-ended"),
        pytest.param("+@b.com-x@y.org", "+@[REDACTED:email]", id="no-local-part-then-address"),
        pytest.param("@decorator.name and a@b", "@decorator.name and a@b", id="no-address"),
    ],
)
def test_email_rule_redacts_whole_addresses(text: str, redacted: str) -> None:
    """Proof: red_proofs.toml#policy-email-starts-where-the-previous-one-ended."""
    assert _redact("email", text) == redacted


@pytest.mark.parametrize("unit", ["a.", "a-", "a@b.", "+"])
def test_email_rule_scans_a_long_run_in_linear_time(unit: str) -> None:
    """A redaction runs on a whole file, so a long run with no address must not cost a scan per word.

    Proof: red_proofs.toml#policy-email-tries-a-run-once.
    """
    import time

    text = unit * 20000
    started = time.process_time()
    _redact("email", text)
    assert time.process_time() - started < 2.0


_EVERY_ORDER = [*permutations(("secret", "phone")), *permutations(("secret", "email", "phone"))]


def _redact_in_order(names: tuple[str, ...], text: str) -> str:
    policy = SourceSecurityPolicy((SourceRule("n", redactions=names),))
    return policy.redact("n/a.md", text, AccessContext("alice", "tenant"))[0]


@pytest.mark.parametrize("names", _EVERY_ORDER, ids="-".join)
@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        pytest.param("**Password:** 555 123 4567", "**[REDACTED:secret]", id="marked"),
        pytest.param("**Token**: (555) 123-4567", "**[REDACTED:secret]", id="marked-brackets"),
        pytest.param("**Password:** 0555 1234567", "**[REDACTED:secret]", id="marked-two-groups"),
        pytest.param("Password: 555 123 4567", "[REDACTED:secret]", id="unmarked"),
        pytest.param("Password: 555 123 4567!zebra", "[REDACTED:secret]", id="value-goes-on"),
        pytest.param(
            "call 555 123 4567 or 555 123 9999, Password: 555 123 4567!zebra end",
            "call [REDACTED:phone] or [REDACTED:phone], [REDACTED:secret] end",
            id="behind-two-markers",
        ),
        pytest.param(
            "token=zebra, call 555 123 4567 now", "[REDACTED:secret], call [REDACTED:phone] now", id="apart"
        ),
    ],
)
def test_a_policy_hides_the_same_text_in_every_order_of_its_rules(
    names: tuple[str, ...], text: str, redacted: str
) -> None:
    """Proof: red_proofs.toml#policy-redaction-reads-every-order,
    red_proofs.toml#policy-redaction-reads-what-a-rule-left,
    red_proofs.toml#policy-redaction-overlap-takes-the-first-marker and
    red_proofs.toml#policy-redaction-counts-every-marker-before-a-match."""
    assert _redact_in_order(names, text) == redacted


@pytest.mark.parametrize("names", list(permutations(("secret", "email", "phone"))), ids="-".join)
def test_a_third_rule_reads_what_two_others_left(names: tuple[str, ...]) -> None:
    """Proof: red_proofs.toml#policy-redaction-reads-a-third-rule-after-two."""
    assert _redact_in_order(names, "Password=ops@x.org+555 123 4567!zebra") == "[REDACTED:secret]"


@pytest.mark.parametrize(
    "names",
    [*permutations(("secret", "email")), *permutations(("secret", "email", "phone"))],
    ids="-".join,
)
def test_secret_with_email_hides_the_host_of_a_uri_in_every_order(names: tuple[str, ...]) -> None:
    """Proof: red_proofs.toml#policy-redaction-reads-every-order."""
    text = "postgresql://app:hunter2@db.example.com:5432/x"
    assert _redact_in_order(names, text) == "postgresql://[REDACTED:secret]:5432/x"


@pytest.mark.parametrize(
    "names",
    [
        ("secret", "secret"),
        ("secret", "phone", "secret"),
        ("phone", "secret", "secret"),
        ("secret", "secret", "phone"),
    ],
    ids="-".join,
)
def test_a_rule_named_twice_is_applied_twice(names: tuple[str, ...]) -> None:
    """Proof: red_proofs.toml#policy-redaction-applies-a-repeated-name-again."""
    text = "Authorization: user0001 zebra4242"
    assert _redact_in_order(names, text) == "Authorization: [REDACTED:secret] [REDACTED:secret]"


@pytest.mark.parametrize(
    "names",
    [*permutations(("email", "phone")), *permutations(("secret", "email", "phone"))],
    ids="-".join,
)
def test_a_span_of_an_email_and_a_phone_is_named_by_the_email(names: tuple[str, ...]) -> None:
    """Proof: red_proofs.toml#policy-redaction-names-an-email-before-a-phone."""
    assert _redact_in_order(names, "write to 555 123 4567@x.org now") == "write to [REDACTED:email] now"


@pytest.mark.parametrize("names", list(permutations(("secret", "email", "phone"))), ids="-".join)
def test_touching_values_of_two_rules_keep_their_own_markers(names: tuple[str, ...]) -> None:
    """Proof: red_proofs.toml#policy-redaction-reads-what-a-rule-left and
    red_proofs.toml#policy-redaction-touching-rules-stay-apart."""
    text = "to ops@example.com+555 123 4567 8, a@b.com"
    assert _redact_in_order(names, text) == "to [REDACTED:email][REDACTED:phone], [REDACTED:email]"
