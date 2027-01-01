# Reviewed team decisions rollout

The first team deployment needs a way for people to control which decisions an agent can cite.
RE-call already has tenant-bound OIDC, PostgreSQL row-level security, source policy, immutable
generations and certified promotion. This rollout uses those controls to move an exact decision
from proposal to review to serving, with an explicit way to withdraw it. The
[operator walkthrough](verify/team-decisions.md) has the commands and prerequisites.

## Changes in dependency order

| Phase | Tasks | Why it comes here | Proof for the merge |
|---|---|---|---|
| 1. Bind existing upload approval to a revision | Carry the reviewed content digest and supersession targets through PostgreSQL validation. Preserve earlier approvals that still apply to unchanged content. Require review after a relevant edit. | The existing staged-upload path must stop transferring approval to changed bytes before it becomes part of a team workflow. | An unchanged upload retains its approval across builds. A changed revision and a stale review both fail to acquire approval. [PR #2033](https://github.com/GiulioDER/RE-call/pull/2033) |
| 2. Store proposals apart from indexed text | Apply migration 0049. Add tenant-scoped immutable revisions, stable keys, predecessor references, content digests and optional validity dates. Add operator initialization, staging and inspection. Make a repeated proposal ID safe to retry. | Drafts and rejected revisions never enter the manifest or embedder. A reviewer can identify exactly what changed and which decision it would replace. | PostgreSQL denies an unprivileged role access to another tenant's rows. Repeating the same draft is safe. Changing content under the same ID is refused. |
| 3. Separate author and reviewer | Require a tenant-bound OIDC subject and explicit reviewer scope. Check source policy, exact revision digest and predecessor. Reject self-review. Record the decision, reviewer and reason. Use the existing mutation receipt and rate-limit path. | A general write credential can suggest content. Approval changes the team's desired corpus and needs a separate authority. | Wrong digest, self-review and cross-project subject each fail. Concurrent reviews of siblings produce one winner. An ordinary writer is denied reviewer scope. |
| 4. Build approved-only candidates | Snapshot the current approved revision of each key. Construct an exact manifest with the revision and hash. Feed verified bytes to the existing builder, validate the generation and record its inventory version. Refuse an incomplete build or an inventory change during the build. | Reusing existing lineage and calibration keeps the same evidence contract across ordinary and reviewed corpora. Stable source identity supports citations across edits. | Pending and withdrawn entries stay out of the generated corpus. Validation produces the expected source count. A stale candidate fails the publication check. |
| 5. Gate promotion, withdrawal and rollback | Require a current approved inventory and certified calibration during promotion. Keep the existing active generation during ordinary approval. Advance a read guard during withdrawal. Permit rollback only to an eligible generation with matching review state and calibration. Expose status to the operator. | A previous deployment or candidate cannot restore a withdrawn decision. A reviewer can withdraw an older still-served revision while keeping a newer approved replacement queued. | Real PostgreSQL calibration and promotion succeed. An uncalibrated candidate is refused. A withdrawal blocks the old active read, stale promotion and stale rollback. A certified replacement recovers service. |
| 6. Serve and operate a pilot | Enable the dedicated strict HTTP profile only for a new project tenant. Provision a source policy, Redis, a local embedder, OIDC subject bindings and separate DB roles. Give readers search and evidence. Keep the reviewer endpoint ready during bootstrap or withdrawal while retrieval refuses. Run the recipe and review the audit trail before admitting a second team. | A narrow deployment gives operators a clear boundary and a reversible adoption decision. | The default MCP inventory is unchanged. The team profile requires its production prerequisites. Reviewers and readers get their assigned scopes. Run the full CI matrix before merge and record one live identity-provider and Redis smoke test before rollout. |

Phase 1 is the base PR. Review the storage and candidate changes before the HTTP profile because
they define what an approval can publish. Deploy the storage migration before enabling the profile.
Keep every project disabled until its identity, source policy and calibration setup are ready.

## Gains and costs

| Choice | Gain | Cost or weakness |
|---|---|---|
| Human review by exact revision | A team can trace the text, reviewer, reason and predecessor. Concurrent edits cannot silently replace a decision. | A scope grants substantial authority. The team still relies on correct identity-provider provisioning, human review and a secure operator connection. |
| Existing immutable generation pipeline | Search and evidence keep the same lineage and certification checks. An interrupted candidate build stays off the read path. | Approval to availability takes a build and representative labels. Small projects may struggle to certify, and rebuild cost grows with corpus size. |
| Whole-project refusal on withdrawal | Every new active read sees the withdrawal guard, including when a stale candidate is waiting. | Unrelated decisions become unavailable until a safe replacement can serve. Requests that already pinned the old snapshot can finish. Measure the recovery time in the pilot. |
| Dedicated opt-in service | The HTTP tool surface is small and the default workflow remains available to other tenants. | Each project needs PostgreSQL, Redis, a source policy and OIDC. A new tenant is required. Cross-project federation and physical database routing need separate integration work. |
| Durable audit history | Teams can investigate rejected, replaced and withdrawn decisions without losing the review trail. | Withdrawal does not purge text from history, backups or past client responses. Set a data classification and retention policy before storing sensitive decisions. |
| Explicit operator cutover | People retain control of the production pointer during the pilot. | Reviewers need a revision ID out of band. There is no queue UI or publication controller. Credential separation and a documented on-call path matter more until these operations are simpler. |

The pilot should record time from approval to first trusted citation, recovery time after withdrawal,
source-policy denials, retry reconciliation and the number of proposals awaiting review. Use one
dedicated project with representative calibration queries. Before broad team adoption, prioritize
a coordinated decision erasure and retention policy, then reduce withdrawal downtime, then automate
candidate build and review handoff. Carry forward tests that prove a withdrawn decision stays out
of every serving path before expanding the topology.
