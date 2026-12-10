# AWS production operations

The supported reference topology is two or more private ECS tasks across two Availability Zones,
an ALB, Aurora PostgreSQL with pgvector and RDS Proxy, Valkey for centralized rate limiting, KMS,
Secrets Manager, and versioned S3 backup receipts. Terraform lives in `infra/aws/`.

## Recovery objectives

The production target is an RPO of at most five minutes and an RTO of at most thirty minutes.
Aurora continuous backups retain thirty five days. Daily snapshots, weekly retained snapshots, and
cross region copies are environment policies. Receipt uploads include a checksum and inherit default
Object Lock retention from the destination bucket. Configure default retention for custom receipt
buckets. Backup receipts record only identifiers, timestamps, the code's latest schema version, and a configuration fingerprint. The generation, row
count, and checksum fields exist but `recall backup create` leaves them empty, so do not take
`RECALL_RESTORE_EXPECTED_CHECKSUMS` from a backup receipt.

## Restore runbook

1. Run `recall backup status --cluster <production-cluster> --region <aws-region>` and record the
   latest restorable time.
2. Run `recall backup restore --source-cluster <production-cluster> --target-cluster <new-cluster>
   --subnet-group <isolated-subnet-group> --kms-key-id <restore-key> --confirm RESTORE_NEW_CLUSTER`.
3. Run the dedicated `restore-drill` ECS task definition against the isolated cluster. It is
   scheduled by EventBridge in the production stack and may also be started manually with the
   same task definition for an incident recovery check. Run schema, extension, role, grant, RLS,
   generation, calibration, checksum, index, and representative database search
   checks. The validator discovers every public tenant scoped table, identified by its
   `tenant_id` column, and requires forced RLS, the canonical tenant policy, and `SELECT` for the
   serving role. It checks that applicable permissive policies preserve tenant isolation.
   After the database checks pass, the same task starts the shipped MCP application against the
   restored writer. It requires `/readyz` to succeed within `RECALL_RESTORE_SMOKE_TIMEOUT_SECONDS`
   (180 seconds by default), then completes an authenticated streamable HTTP MCP
   handshake, verifies the configured search tool surface, and executes `recall_search` using the
   representative chunk identifier. The receipt is not successful unless this application smoke
   passes too. The smoke uses a task local static token only for the isolated drill; it does not
   change production OIDC configuration.
   The drill names its restored cluster and writer `<source>-drill-*` and refuses any other target,
   because the drill task role may delete only resources under that prefix. It reads every required
   setting before it starts the restore, so a misconfigured drill creates nothing.
   The secret named by `restore_validation_dsn_secret_arn` holds `RECALL_RESTORE_VALIDATION_DSN`,
   a DSN template with `{host}` as its sole PostgreSQL host. The drill uses the restored writer's
   port when the template omits a port or uses `{port}`, and checks that any literal port matches
   the writer. PostgreSQL service and address overrides are refused for this connection.
   A stopped drill task starts its cleanup and has 120 seconds to finish it. Deleting an Aurora
   instance can take longer, so a stopped drill can leave its `<source>-drill-*` cluster behind.
   Every drill tags what it creates `recall:restore-drill=true`, and before restoring it deletes
   drill clusters that carry the tag, the `<source>-drill-` prefix, and are older than six hours,
   recording each in `reaped_stale_drills` in its receipt. A leftover is therefore removed by the
   next scheduled drill. Cleanup checks the restore drill tag before deleting a cluster or writer.
   The drill role may list clusters and can delete only drill-named ones.
   `RECALL_RESTORE_SECURITY_GROUP_IDS` lists the security groups attached to the restored cluster;
   the stack sets it to the data security group, which admits the drill task on 5432. The drill
   task role may use only the stack's data key (`kms_key_arn`, or the key the stack creates), so
   `restore_kms_key_id` must name that same key.
   The validation task must set `RECALL_RESTORE_TENANT`, `RECALL_RESTORE_EXPECTED_GENERATION`,
   `RECALL_RESTORE_EXPECTED_ROLE`, and `RECALL_RESTORE_REPRESENTATIVE_CHUNK_ID`. The latter names
   a known chunk in that tenant and makes the database search check prove tenant bound vector
   search and representative retrieval. A representative chunk qualifies when it is among the nearest
   cosine matches in that tenant and generation. The calibration check resolves the published artifact against
   the tenant and generation, including its query set and artifact checksum.
   `RECALL_RESTORE_EXPECTED_CHECKSUMS` must contain 32 lowercase hexadecimal characters per digest
   for both `recall_chunks_v1` and `recall_generations`. The production task defaults to `RECALL_RESTORE_CHECKSUM_MODE=bounded`
   and hashes at most `RECALL_RESTORE_CHECKSUM_LIMIT` rows per table, ordered by each table's
   primary key. This bounds checksum work as the corpus grows, but it cannot detect corruption
   outside that deterministic prefix. Generate the expected checksums with the same mode and
   limit. Set the mode to `full` for an explicit high assurance run that hashes every visible row.
   Each successful receipt records the selected mode, row limit, and measured duration per table.
   The validation role must be a non-superuser role without `BYPASSRLS`, with `SELECT` on the
   restored serving tables.
4. Freeze writes, keep the old production target, and cut over by repointing the serving secrets
   to the restored cluster. Cutover and rollback are manual operator steps; RE-call has no command
   for them.
5. If smoke tests or monitoring fail, repoint the serving secrets back to the previous target.
6. The drill receipt records the source, target, restore response, validation result, checksum mode,
   row limit and per table checksum durations, and the application smoke result. Record the measured
   restore duration, effective RPO, and rollback result yourself. Alert when no successful drill
   exists in seven days. Periodically
   run one full mode drill against a production sized dataset to measure the coverage and RTO
   tradeoff before changing the bounded row limit.

The scheduled restore drill runs a dedicated ECS task definition, execution role, and task role.
The serving task has no application IAM role and makes no bootstrap AWS calls. Its execution
role injects the pinned secrets. The restore task role is the only application task role that receives the narrowly
scoped RDS restore, instance creation, tagging, and cleanup actions.

## Offline Terraform validation

Use `offline_plan = true` only for a nonproduction validation plan. Supply an explicit
`aws_account_id` and at least two `availability_zones` so the plan does not query AWS metadata.
A precondition on the serving ECS service refuses any plan that combines `offline_plan` with
`environment = "production"`. `environment` becomes `RECALL_ENV`, so it must be `development` or
`production`; give a nonproduction stack its own `name` instead.

```bash
terraform -chdir=infra/aws plan -refresh=false \
  -var='offline_plan=true' \
  -var='environment=development' \
  -var='name=recall-staging' \
  -var='aws_account_id=123456789012' \
  -var='availability_zones=["eu-west-1a","eu-west-1b"]'
```

## Secret rotation

Publish a new Secrets Manager version, deploy replacement tasks, verify `/readyz`, verify the task
secret version, and drain the old tasks. Rotate database credentials through RDS Proxy before
revoking the old version. Rotate Valkey credentials with the overlapping token sequence. Rotate
provider and MCP credentials by validating a real authenticated call before revocation. Never put a
secret value in Terraform state, task definition JSON, logs, backup receipts, or this repository.

Before planning a rollout, the deployment identity resolves each configured serving secret's
version ID and supplies `serving_secret_version_ids`, keyed by the container environment name.
The map must exactly match the configured serving DSN, Redis URL, and optional provider secret.
Supply base Secrets Manager ARNs without a JSON-key, stage, or version suffix. Terraform pins
each `valueFrom` to that ID and derives the propagated task-definition version tags from the same
map. Only nonsecret identifiers enter the plan. After rotation, update the pins and roll the new
task definition; forcing a deployment of the old pinned definition keeps the old versions.

Version verification requires both `RUNNING` and `HEALTHY` ECS task status as well as matching
tags. The container health check calls `/livez`; the separate `/readyz` and authenticated-call
checks above remain necessary before revocation.

Verify the rollout with `recall secret verify --cluster <cluster> --service <service> --versions
'{"RECALL_SERVING_DSN":"<version-id>","RECALL_REDIS_URL":"<version-id>"}'`. The command rejects
an empty expected map and exits nonzero if any running task is missing a version.

## Edge limits and alarm delivery

The ALB WAF inspects only the first 8 KiB of a request body. Its common rule group's
`SizeRestrictions_BODY` rule counts oversized bodies because a valid 4096-character Unicode
query can exceed 8 KiB. The pinned MCP SDK caps HTTP request bodies at 4 MiB before parsing,
checking both Content-Length and received chunks. The application's query bound, source restrictions, per-IP limit, and
remaining managed blocking rules still apply; counting a body does not mean WAF inspected its
unseen suffix. See the [AWS body inspection limits](https://docs.aws.amazon.com/waf/latest/developerguide/web-acl-setting-body-inspection-limit.html).
The body cap is implemented by the [pinned MCP transport middleware](https://github.com/modelcontextprotocol/python-sdk/blob/v2.2.0/src/mcp/server/transport_security.py).

The stack-owned KMS key and SNS topic permit CloudWatch publication only from this account's
stack alarm ARN prefix. If `kms_key_arn` selects an external key, its owner must grant
`cloudwatch.amazonaws.com` `kms:GenerateDataKey*` and `kms:Decrypt`, with `aws:SourceAccount`
equal to the deployment account and `aws:SourceArn` matching
`arn:aws:cloudwatch:<region>:<account>:alarm:<name>-<environment>-*`. Terraform does not replace
that external policy. Confirm the email subscription and exercise an alarm delivery in staging
before relying on notifications. See [AWS encrypted SNS publisher permissions](https://docs.aws.amazon.com/sns/latest/dg/sns-key-management.html).
