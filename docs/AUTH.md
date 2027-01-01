# Authentication and multi-tenancy

RE-call serves two transports with deliberately different security postures.

| Transport | Listener | Auth | Tenancy |
|---|---|---|---|
| `stdio` (default) | none — a private pipe to one client | not required | one tenant, `RECALL_TENANT` |
| `streamable-http`, `sse` | TCP socket | **required, enforced at startup** | one tenant per token |

`stdio` needs no authentication because there is no remote caller: the client owns the process and
the pipe *is* the boundary. The HTTP transports open a socket, and starting one with no
authentication configured at all **raises `AuthConfigError` and refuses to boot**. That is a
deliberate choice over logging a warning — a warning produces a server that comes up looking
healthy with every memory in it readable by anything that can reach the port, and the warning is
found afterwards.

There are two ways to configure it, and exactly one may be active:

| Mechanism | Set | Use |
|---|---|---|
| **Static token file** | `RECALL_AUTH_TOKENS_FILE` | Development. Refused when `RECALL_ENV=production`. |
| **OIDC provider** | `RECALL_OIDC_ISSUER` + `RECALL_OIDC_AUDIENCE` + `RECALL_OIDC_TENANTS`, **and** one of `RECALL_OIDC_SUBJECT_TENANTS` / `RECALL_OIDC_TRUST_TENANT_CLAIM` | Production. See [below](#taking-identity-from-an-oidc-provider). |

## Provisioning tokens

Tokens come from a **file**, named by `RECALL_AUTH_TOKENS_FILE`. There is no environment variable
that accepts a raw token, and that omission is intentional: environment variables leak through
`/proc/<pid>/environ`, `ps e`, container inspection APIs, crash dumps, and every child process the
server spawns. A file is also what Kubernetes and Docker mount for secrets anyway, and unlike an
env var it can be permission-checked.

```bash
python -c 'import secrets; print(secrets.token_urlsafe(32))'
```

```json
{
  "principals": [
    {
      "name": "research-agent",
      "token": "PASTE_THE_GENERATED_TOKEN_HERE",
      "tenant": "team-research",
      "scopes": ["recall:read", "recall:write"]
    },
    {
      "name": "retention-job",
      "token_sha256": "REPLACE_WITH_THE_SHA256_OF_A_32_CHAR_TOKEN",
      "tenant": "team-research",
      "scopes": ["recall:forget"],
      "expires_at": "2027-01-01T00:00:00Z"
    }
  ]
}
```

```bash
sudo install -o "$USER" -m 600 tokens.json /etc/recall/tokens.json
export RECALL_AUTH_TOKENS_FILE=/etc/recall/tokens.json
```

> ⚠️ **Keep the token file outside `RECALL_INDEX_ROOT`**, which defaults to the server's working
> directory. `recall_index` reads files as the server's own user, so a token file sitting in the
> index root is a file an authenticated principal can ask the server to index and then read back
> through `recall_search` — other tenants' credentials included. `chmod 600` does not help against
> that, because the server is the owner. Indexing now refuses anything the corpus glob excludes,
> so `tokens.json` is no longer reachable that way; keeping it on a different path means you are
> not relying on that one check. Prefer `token_sha256` over `token` for the same reason: then
> there is no recoverable credential on disk at all.

`token_sha256` accepts a precomputed digest, so an operator provisioning access never has to write
a live credential to disk in recoverable form:

```bash
python -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest())' "$TOKEN"
```

### Fields

| Field | Required | Notes |
|---|---|---|
| `name` | yes | Identifies the principal in logs. Must be unique. |
| `token` *or* `token_sha256` | exactly one | Plaintext must be ≥ 32 characters. The floor is not configurable. |
| `tenant` | no (defaults to `default`) | **The isolation boundary.** Selects the store, and therefore the RLS namespace. |
| `scopes` | no (defaults to `["recall:read"]`) | Least privilege by default. |
| `expires_at` | no | ISO-8601 **with an offset**. A naive timestamp is refused at startup, not at first request. |

Anything malformed refuses to start. Nothing is skipped — a skipped entry is either a principal
that cannot authenticate, or worse, one that authenticates into the wrong tenant.

## Scopes

Scopes mirror the risk each tool actually carries, rather than collapsing into read/write:

The full, authoritative tool→scope list is in [API.md](API.md); the read row below is abbreviated
to the ones an operator sizes a token against.

| Scope | Tools | Why separate |
|---|---|---|
| `recall:read` | `recall_search`, `recall_evidence`, `recall_stats`, and the reasoning/inspection tools (`recall_tenants`, `recall_job_status`, `recall_calibration_status`, `recall_rewrite_plan`, `recall_reasoning_*`) | |
| `recall:write` | `recall_index`, `recall_ingest`, `recall_calibration_run`, `recall_report_stale`, `recall_report_use`, and the lite `recall_remember` | Indexing burns embedding spend — with a paid embedder that is real money. |
| `recall:fact_write` | `recall_apply_fact` | Applies a reviewed structured fact through the provenance controller. Deliberately NOT implied by `recall:write`: adding memory and asserting a fact the ledger will serve are different grants. |
| `recall:forget` | `recall_forget`, `recall_withdraw`, `recall_source_status`, and the Lite `recall_forget_memo` | Deletion is irreversible. Reading an exact source’s erasure status also requires this scope. |
| `recall:team_review` | `recall_team_decision` inspect, approve, reject and withdraw | Dedicated production team profile; requires OIDC subject binding and source policy. Grant to designated reviewers. See [Reviewed team decisions](TEAM_DECISIONS.md). |
| `recall:admin` | `recall_calibration_publish` | Publication changes the serve/abstain decision for the whole tenant. Deliberately NOT implied by write: a principal that may add memory should not be able to change what every query trusts. |
| `recall:federate` | Configured cross tenant retrieval routes | Explicitly permits a route plan to select more than the authenticated principal's owning tenant. The owning tenant must itself be on the route, and under `RECALL_OIDC_SUBJECT_TENANTS` every tenant the route selects must be bound to the subject. The process allowlist and each selected route generation remain mandatory. |

A principal holding only `recall:read` gets a `PermissionError` from `recall_index`, and the
denial is logged with the principal name.

Since 0.10.0, publishing a calibration requires `recall:admin`; a write token that published
before that release must be re-provisioned with the extra scope (static tokens: add it to `scopes`
in the token file; OIDC: grant it in the identity provider's role). The full tenant inventory from
`recall_tenants` is also admin-only now, so a plain read principal sees only its own tenant.

## Running it

```bash
export RECALL_TRANSPORT=streamable-http
export RECALL_AUTH_TOKENS_FILE=/etc/recall/tokens.json
export RECALL_AUTH_ISSUER_URL=https://recall.example.com
export RECALL_AUTH_RESOURCE_URL=https://recall.example.com
export RECALL_HOST=127.0.0.1        # default; set 0.0.0.0 deliberately, never by inheritance
export RECALL_PORT=8000
python -m recall_mcp.server
```

The two URLs are published in the server's protected-resource metadata so a client knows where to
get a token and which audience it is for. When you provision tokens by hand, set both to the
server's own public URL.

`RECALL_AUTH_RESOURCE_URL` also sets the DNS-rebinding allowlist: requests whose `Host` (and
`Origin`, when sent) do not name that host are refused, while `/livez` and `/readyz` stay green.
The configured URL is stripped and lowercased, and its host is accepted with or without the
scheme's default port. A client that
reaches the server under another name (an in-cluster service name, or a proxy that rewrites
`Host`) needs that name in `RECALL_ALLOWED_HOSTS=recall.internal:8000,...`.

Clients send the token as an ordinary bearer credential:

```
Authorization: Bearer <token>
```

**Terminate TLS in front of this server.** A bearer token over plaintext HTTP is readable by every
hop in between.

## Attributing calls to a session

On an HTTP transport, the scope and tenant check every tool call passes writes one line to the
`recall.mcp.access` logger, at INFO when the call is allowed and at WARNING when it is denied
(with `RECALL_LOG_FORMAT=json` each field is also a key of its own):

```
access outcome=allowed principal='research-agent' tenant='team-research' scope=recall:read tool=recall_search session=5f0c... client=claude-code
```

A search that reaches other tenants writes a second line for that decision, with
`scope=recall:federate` and `tenant` listing every tenant the route selected, comma separated;
a federation the token may not make is `denied` there. `allowed` means these checks passed, not
that the call ran: the rate limiter and the idempotency key requirement run after the scope and
tenant check, the clearance check can refuse the call after either line, and none of them writes
an access line of its own.

The principal and tenant come from the verified token. The session and client are what the client
says: the session is the `threadId` in a tool call's `_meta` when there is one (Codex sends its
chat id there), else the `X-Recall-Session` header; the client is the `X-Recall-Client` header.
They attribute a call to a session; they never
authorize one, because any holder of the token can send any value. A value outside letters, digits
and `._:@-`, or longer than 128 characters, is logged as `invalid`. stdio writes no access line.

`scripts/mcp_headers_helper.py` prints the three headers as JSON with a fresh session per run, for
a client that asks a command for its headers. It reads the token from the file named by
`RECALL_MCP_TOKEN_FILE` (keep it mode 600) and the client label from `RECALL_MCP_CLIENT_NAME`.
It uses only the standard library and is not in the wheel or the sdist: copy it from the
repository to the client machine, which does not need RE-call installed.

Claude Code runs a server's `headersHelper` at session start and on reconnect. Declare the server
at user or local scope: a helper of a project `.mcp.json` server does not receive credential
environment variables.

```json
{
  "mcpServers": {
    "recall": {
      "type": "http",
      "url": "https://recall.example.com/mcp",
      "headersHelper": "python /path/to/scripts/mcp_headers_helper.py"
    }
  }
}
```

Codex caches the output of its `http_headers_helper` per process, so its session header is one
per process; the chat id it sends as `threadId` with each tool call is what separates its chats,
and it takes precedence. Measured on Codex 0.166; check it on the version you run.

## Taking identity from an OIDC provider

The token file is a development affordance, and `load_token_registry` **refuses to load it when
`RECALL_ENV=production`**. In production, identity comes from an external provider instead, so
revocation, rotation and expiry belong to the IdP rather than to whoever remembers to edit a file.

```bash
export RECALL_TRANSPORT=streamable-http
export RECALL_OIDC_ISSUER=https://idp.example.com
export RECALL_OIDC_AUDIENCE=recall-prod       # the audience this server accepts
export RECALL_OIDC_TENANTS=acme,globex        # the tenants this deployment serves
export RECALL_OIDC_SUBJECT_TENANTS=alice@corp:acme,svc-etl:globex   # who may name which tenant
                                              # (or RECALL_OIDC_TRUST_TENANT_CLAIM=1; see below)
export RECALL_AUTH_RESOURCE_URL=https://recall.example.com
python -m recall_mcp.server
```

`RECALL_OIDC_ALGORITHMS` is optional and defaults to the asymmetric set (`RS256`, `RS384`, `RS512`,
`ES256`, `ES384`, `PS256`, `PS384`, `PS512`). Symmetric and unsigned algorithms are refused at
construction rather than merely omitted: with a published verification key, an HMAC algorithm *is*
the algorithm-confusion attack. An algorithm outside the serviceable set is also refused at boot,
because the JWKS loader serves RSA and EC keys only, and an unserviceable entry would otherwise
boot cleanly and then reject every token.

### The token this server expects

| Claim | Required | Notes |
|---|---|---|
| `iss` | yes | Must equal `RECALL_OIDC_ISSUER`, an HTTPS URL with a host and without a query or fragment. |
| `aud` | yes | Must contain `RECALL_OIDC_AUDIENCE`. |
| `exp` | yes | A token with no expiry never stops being valid, so absence is refused. |
| `tenant` | yes | **The isolation boundary.** Must be in `RECALL_OIDC_TENANTS`. Leading or trailing whitespace is refused, not trimmed. |
| `scope` | no | Space-delimited string or JSON list. Unrecognised scopes are **dropped**, not refused, so a token with none gets a principal that can do nothing. |
| `azp` | conditional | Required to name us when `aud` carries several audiences (OIDC Core 3.1.3.7). |
| `sub` | conditional | **Required whenever `RECALL_OIDC_SUBJECT_TENANTS` is set** — it is the binding's lookup key, and its absence is refused with `missing_subject`. Under `RECALL_OIDC_TRUST_TENANT_CLAIM` it is optional and only names the principal in logs, falling back to the tenant. |

`RECALL_AUTH_ISSUER_URL` is **not** required here: it defaults to `RECALL_OIDC_ISSUER`, because
with a provider there is exactly one right answer and restating it is a chance to state it
differently, at which point clients are sent to a provider that did not sign the tokens this
server accepts.

### Migrating from the static token file

Setting `RECALL_OIDC_ISSUER` and `RECALL_AUTH_TOKENS_FILE` together refuses to boot **unless you
declare which is active**, because two trust models with no stated precedence means one of them is
sitting in the configuration looking effective. Declaring it is what makes a staged cutover
possible:

```bash
RECALL_AUTH_MODE=static   # step 1: add every OIDC variable, change nothing. Verify.
RECALL_AUTH_MODE=oidc     # step 2: flip one variable. Rollback is flipping it back.
                          # step 3: remove RECALL_AUTH_TOKENS_FILE at leisure, then the mode.
```

The OIDC block is **validated** whenever it is present, even under `mode=static`, so step 1 is a
real rehearsal: a malformed subject binding, an unserviceable algorithm or a missing decision fails
there rather than at the flip. Only the *token file* is conditionally loaded, because loading it has
a side effect that must not happen while it is standing down (see production, below).

Two limits, stated because discovering them mid-cutover is the expensive way:

- **`RECALL_ENV=production` cannot run step 1.** Production refuses the static token file outright,
  and under `mode=static` that file is the active mechanism, so the rehearsal step is refused on
  an HTTP transport. (On stdio the file is never loaded: stdio authenticates nobody, so the server
  warns that the tokens are unused and starts.) A production host still swaps in one revision; stage the cutover
  somewhere the token file is allowed, and treat production as the flip alone.
- **Rollback needs two things kept.** Flipping `mode` back to `static` is a rollback only while the
  token file still exists, so do not remove it until you have renounced rollback. Set
  `RECALL_AUTH_ISSUER_URL` explicitly for the duration too. It is defaulted from the OIDC block
  only while `RECALL_AUTH_MODE` selects OIDC; under `mode=static` an HTTP transport requires it,
  so leaving it unset makes the static half of the cutover refuse to start.

Without `RECALL_AUTH_MODE`, both-set still refuses. The guard was never wrong, only too broad.

### Why the tenant list is mandatory

`RECALL_OIDC_TENANTS` has no default and absent does not mean "every tenant". The IdP vouches for
*identity*; it knows nothing about this deployment's topology. A token reading `tenant: initech`
is not forged merely because initech was never provisioned here — but admitting it would open a
store for a namespace no operator configured, which is RE-call creating tenants on the say-so of a
third party. A token naming an unlisted tenant is refused with reason `tenant_not_allowed`.

### Who may name a tenant: one of these two is required

The allowlist bounds **which** tenants exist. It does not bind **who** may name one: nothing
correlates `sub` with `tenant`, so on its own, any subject that can obtain a token from your issuer
with `aud = RECALL_OIDC_AUDIENCE` reaches whichever provisioned tenant its claim names.

The server therefore **refuses to boot** unless you answer the question one way or the other.

**Either pin the mapping here.** A subject reaching a tenant it is not bound to is refused with
`subject_tenant_mismatch`, even though the tenant is provisioned and the token is genuine:

```bash
RECALL_OIDC_SUBJECT_TENANTS=alice@corp:acme,svc-etl:globex
```

Repeat a subject to give it several tenants (`svc-etl:acme,svc-etl:globex`). A subject absent from
the map is refused with `subject_not_bound`, and with a binding configured a token carrying no
`sub` is refused outright, because `sub` is the lookup key.

**Or declare that your IdP is authoritative for the claim:**

```bash
RECALL_OIDC_TRUST_TENANT_CLAIM=1
```

This is a legitimate and common deployment, and it means exactly one thing: **the `tenant` claim is
minted by the IdP from an authoritative subject-to-organisation mapping.** If it can be set from a
user-editable profile attribute, a client-requested claim, or a self-service app registration, then
it is caller-controlled, and a caller-controlled claim selecting the RLS namespace is a cross-tenant
read. The `azp` check covers only the multi-audience case; a same-audience token from another
subject of the same IdP is indistinguishable from a legitimate one.

Setting both refuses to boot: they answer the same question differently, and whichever won, the
other would sit in the configuration looking effective.

The binding is checked **after** signature verification, for the same reason the tenant allowlist
is: ahead of it, a forged token would answer "is this a known subject here?" for a caller holding
no credential.

The **allowlist** check runs after signature verification for the same reason. Ahead of it, the
reply would differ between a forged token naming a real tenant (`bad_signature`) and one naming an
unknown tenant (`tenant_not_allowed`), which enumerates your tenant list to a caller holding no
credential at all.

### Rejection reasons

Every refusal carries a stable `reason` slug, and they are logged rather than collapsed into
"invalid token", because `bad_signature` and `unknown_kid` are two different events: a forgery
attempt, and a key rotation this process has not caught up with yet.

`IdentityProviderUnavailable` is logged distinctly from a token rejection. The MCP SDK's
`verify_token` can only return a token or `None`, so the 401/503 distinction cannot survive that
hop — but "the IdP is unreachable" and "somebody is forging tokens" call for opposite responses,
so it survives into the log.

## How tenant isolation actually works

A `PgVectorStore` is bound to one tenant for its lifetime, and the row-level-security policy
compares each row against `recall.tenant_id`. The shared pool applies that GUC with `SET LOCAL`
inside every transaction, so PostgreSQL discards it at commit or rollback. Isolation therefore
holds even if a `WHERE tenant_id = …` predicate is ever forgotten, without making a connection
permanently belong to one tenant.

The server keeps one shared pool per process (`recall_mcp/stores.py`). Tenant stores are lightweight
cached views over that pool. Store creation is lazy, apart from the bounded readiness sample, so a
large configured tenant set does not open every tenant at startup. A readiness pass checks the
shared control plane once and then probes at most `RECALL_READINESS_TENANT_PROBES` tenant stores.

Stores are created on first use, and a tenant exists only if an operator provisioned it: a token
for it in the static file, or an entry in `RECALL_OIDC_TENANTS`. Nothing a caller sends can add
one.

The connection ceiling is `RECALL_POOL_SIZE` for the whole process, **independent of how many
tenants are provisioned**, because the tenants share one pool (`StoreRegistry.max_connections`).
`RECALL_CONNECTION_BUDGET` is an explicit upper bound and startup refuses a pool size above it.
`RECALL_MAX_TENANTS` bounds the configured tenant allowlist before the registry is created. The
figures, together with the number of readiness probes, are logged at startup.

> **RLS does not apply to superusers.** A role with `SUPERUSER` or `BYPASSRLS` ignores the policy
> entirely, leaving only the query predicates. The server checks this at startup: authenticated
> multi-tenant HTTP refuses to start on such a role, and single-tenant or stdio serving logs a
> warning and continues (see [SECURITY_MODEL.md](SECURITY_MODEL.md)). Connect as an unprivileged
> role.

## Source-policy clearance

A source policy (`RECALL_SOURCE_POLICY`) admits a source only when the caller's clearance reaches
the rule's classification and, for a rule with `allow_egress`, the caller may egress. Over MCP
both come from server-side configuration, never from a claim the caller or its IdP chose:

- **Token file:** optional `"clearance"` (`public`, `internal`, `confidential` or `restricted`)
  and `"egress_allowed"` (a JSON boolean) on each principal. An unknown value refuses to load.
- **OIDC:** `RECALL_OIDC_SUBJECT_CLEARANCE=alice@corp:confidential,svc-etl:internal+egress`, keyed
  on the verified `sub` and split on the last colon like `RECALL_OIDC_SUBJECT_TENANTS`. `+egress`
  allows egress. A malformed entry, an unknown clearance or a subject named twice refuses at boot.

A principal or subject not listed is `internal` with no egress, the policy's own default. An IdP
`clearance` claim is ignored for the same reason the tenant claim needs a binding: the server
cannot tell how it was minted.

With a source policy configured, the caller's egress permission controls whether hosted models may
read its passages, whether or not any rule sets `allow_egress`: the answerability judge, the task
decisions model, the text re-ranker (`RECALL_RERANK_MODEL=voyage`), and the answer, query expansion
and evidence proof models of `recall_reasoning_query`. A reasoning model on this host needs no egress: see
[the security model](SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).

## Limits of the static token scheme

Stated plainly, because the alternative is discovering them in production. Every one of these is a
property of the **token file**, and the OIDC path above exists because of them:

- **No revocation without a restart.** The token file is read at startup.
- **No rotation protocol.** Overlapping validity is manual: add the new token, restart, migrate
  clients, remove the old one, restart again.
- **Bearer means bearer.** A leaked token grants that principal's access until it is removed.
  There is no proof-of-possession and no audience binding.
- **`token_sha256` bypasses the length floor.** Length cannot be recovered from a hash, so a
  digest-provisioned token is accepted however weak the plaintext was. Generate tokens with
  `secrets.token_urlsafe(32)` and the point is moot; the trade is that plaintext never touches
  disk.
- **Rate limits are per process.** Per-tenant call budgets and an indexing byte quota do ship
  (`recall_mcp/limits.py`, tuned with `RECALL_RATE_*_PER_MIN` and `RECALL_INDEX_BYTES_PER_HOUR`;
  see [SECURITY_MODEL.md](SECURITY_MODEL.md)). With `RECALL_RATE_LIMIT_BACKEND=local`, the default,
  the buckets are in-memory and unshared, so N worker processes admit roughly N times each rate.
  `RECALL_RATE_LIMIT_BACKEND=redis` (with `RECALL_REDIS_URL`) shares them across workers, and
  `RECALL_ENV=production` refuses any backend but `redis`. The Redis backend also requires an
  `idempotency_key` on every write, forget and admin call.

Against [the OIDC path](#taking-identity-from-an-oidc-provider), item by item, since the split is
not a clean prefix:

- **Revocation** and **rotation** are answered. Both belong to the IdP, and a key roll is a JWKS
  refresh the server picks up on its own.
- **Bearer means bearer** is *partly* answered. OIDC adds audience binding (`aud`, plus the `azp`
  check on multi-audience tokens) and an enforced `exp` carried onto the principal. It does not add
  proof-of-possession: a stolen JWT still works until it expires.
- **The `token_sha256` length floor** does not exist under OIDC — there is no token file.
- **Rate limits** are unchanged: per process with the local backend, shared with Redis. That one
  is orthogonal to identity.

## Production secret rotation

Production AWS tasks should use OIDC and AWS Secrets Manager. The task role reads only the named
secret versions it needs, and ECS replaces tasks gradually so old and new versions overlap. Database
rotation is performed through RDS Proxy, provider credentials are tested with a real provider call,
and Valkey credentials use its supported overlapping token sequence. Rotation receipts contain
secret names and version identifiers only. Use `/startupz` and the task version verification command
to confirm that every replacement task has loaded the intended versions before revoking the old
version.

The static file is intended for the case it handles honestly: a small number of machine principals
provisioned out of band, in development. `RECALL_ENV=production` refuses it outright.
