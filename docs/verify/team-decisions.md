# Reviewed team decisions

A project can keep agent proposals separate from the generation its members trust. A reviewer
approves one exact revision against its stated predecessor. The approved text becomes searchable
after an operator builds a candidate, publishes matching calibration and promotes the candidate.

## Reach it

Use a new PostgreSQL generation tenant per project. Apply the packaged schema with the migration
role. Generate the normal strict serving grants and the additional
`recall schema grants --team-decisions --role ROLE` grants for the dedicated server role. Keep the
tenant initialization, candidate build and publication connection with operators. The server role
can stage and review decisions through MCP. It cannot mark a candidate as reviewed or reserve a
tenant for this feature.

On that server set `RECALL_TEAM_DECISIONS=1`, `RECALL_ENV=production` and
`RECALL_TRANSPORT=streamable-http`. Set up [OIDC and explicit subject-to-tenant
bindings](../AUTH.md), the production Redis rate limiter, and `RECALL_SOURCE_POLICY_FILE`.
Choose a local embedder. Give the indexing principal and authors indexing access to the project
prefix `s3://recall-team-decisions/PROJECT`. Give the intended readers and reviewers retrieval
access there. Use the same source policy and embedder for the operator build and the serving
process. These URIs identify database-backed decisions and never require an S3 bucket.

Grant agent authors `recall:write` and grant designated human reviewers `recall:team_review` in
the identity provider. Grant `recall:read` to people or agents who may search for published
decisions. Use separate identities for the reviewer and the author. A review claim belongs to the
signed OIDC issuer and subject. Configure the identity provider so agent accounts cannot obtain
reviewer scope. Server-side scope checks apply to every tool action.

## Drive it

1. Run `recall --tenant PROJECT team init` and `recall --tenant PROJECT team enable` on the
   operator connection. The project needs an empty generation tenant. Existing projects require a
   separate tenant and a reviewed import. The dedicated service reports `review_only` on `/readyz`
   when the tenant is enabled and no generation is readable. Search still refuses in this state.
2. An author calls `recall_team_decision` with `action="propose"`, a stable lowercase `key`, a
   fresh 32-character lowercase hexadecimal `revision`, and the Markdown `content`. For a replacement,
   set `expected_revision` to the latest reviewed revision for the same key. Supply a unique
   `idempotency_key` for each mutation and reuse it for a transport retry. Operators can also use
   `recall --tenant PROJECT team propose KEY FILE [--expected REVISION]`.
3. Give the reviewer the proposal revision. The reviewer calls `inspect` to obtain the exact
   text and digest. They submit `approve` or `reject` with the same revision, that digest and a
   short reason. To correct stale work, the author proposes a new revision against the latest
   approved predecessor. The source policy redacts texts on the MCP and CLI proposal paths.
4. With the production route settings and the operator connection, run
   `recall --tenant PROJECT team build`. Supply `--embedder-revision` or
   `--embedder-artifact-digest` when the selected embedder needs a pinned identity. The command
   yields a validated generation ID and counts. Use
   `recall --tenant PROJECT calibration calibrate --generation GENERATION --queries LABELS --publish`
   with project-relevant labels. Promote the certified generation with
   `recall --tenant PROJECT generation promote GENERATION`. Search with `recall_search`; test cited
   text with `recall_evidence`.
5. To stop serving an approved revision, a reviewer calls `withdraw` with its exact revision, a
   reason and a fresh idempotency key. A new search refuses the old generation after the
   withdrawal commits. Build, calibrate and promote a replacement. A rollback must satisfy
   the current review inventory and certification, so rollback can restore a compatible build
   for the same inventory. Run `recall --tenant PROJECT team status` to see which approval
   inventory is active and whether a withdrawal is blocking it.

Run the automated checks from the checkout root.

```verify
python -m pytest -q tests/test_team_decisions.py
```

## Evidence

With a disposable `RECALL_TEST_DSN`, the tests build and validate the reviewed inventory, publish
real matching calibration, then exercise the active pointer, withdrawal, replacement and rollback
on PostgreSQL. Without a database, the PostgreSQL tests skip. Keep the report with skip counts and
the generation IDs when verifying a deployment.

## Gotchas

- Approval queues a revision for publication. The existing active generation can continue to serve
  until cutover. Withdrawal favors source integrity and takes the whole project offline until a
  safe replacement can serve. Requests that already pinned the old snapshot can finish.
- A project with very few approved decisions, or zero after a withdrawal, may lack enough
  representative evidence for certification. Keep it in refusal and collect a defensible label set.
- Start with one project per tenant on a dedicated single-database service. The team profile
  excludes federation, the enterprise control plane, multimodal search and atomic rescue. Rollout
  requires Redis, a source policy, OIDC provisioning, calibration labels and a trusted operator.
  Provision reviewed tenants only through their dedicated serving profile.
- Withdrawal controls service visibility. Draft, rejected and withdrawn texts and the audit history
  are stored in the database. Establish a retention policy before using them for sensitive content.
  The source-forget path targets generation data, and the decision review table requires a separate
  erasure procedure. A database credential or an operator with direct historical generation access
  crosses the reviewer boundary. Keep those credentials off clients.
- Reviewers currently receive a revision out of band. The rollout has no reviewer inbox or automated
  publication controller. If an HTTP mutation reports reconciliation after a lost response, inspect
  the revision with a reviewer to establish its durable state.
