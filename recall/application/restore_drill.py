"""Scheduled restore drill entry point.

The task creates a new cluster through Aurora PITR, emits a receipt, and leaves cutover to the
operator. Environment variables are identifiers only and must be supplied through ECS secrets or
task configuration, never through source control.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import threading
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from dataclasses import dataclass
from time import monotonic

from datetime import UTC, datetime, timedelta

from recall.ops.backup import DRILL_TAG, BackupManager
from recall.ops.restore import RestoreValidation, validate_restored_database
from recall.ops.restore_smoke import _smoke_timeout_seconds, run_application_smoke

if TYPE_CHECKING:
    from psycopg import Connection


_CHECKSUM_QUERIES = {
    "recall_chunks_v1": (
        "SELECT md5(COALESCE(string_agg(md5(row_to_json(t)::text), '' "
        "ORDER BY md5(row_to_json(t)::text)), '')) FROM (SELECT * FROM recall_chunks_v1) t"
    ),
    "recall_generations": (
        "SELECT md5(COALESCE(string_agg(md5(row_to_json(t)::text), '' "
        "ORDER BY md5(row_to_json(t)::text)), '')) FROM (SELECT * FROM recall_generations) t"
    ),
}

_CHECKSUM_TABLES = frozenset(_CHECKSUM_QUERIES)

_BOUNDED_CHECKSUM_QUERIES = {
    "recall_chunks_v1": (
        "SELECT md5(COALESCE(string_agg(md5(row_to_json(t)::text), '' "
        "ORDER BY md5(row_to_json(t)::text)), '')) FROM ("
        "SELECT * FROM recall_chunks_v1 "
        "ORDER BY tenant_id, generation_id, chunk_id LIMIT %s) t"
    ),
    "recall_generations": (
        "SELECT md5(COALESCE(string_agg(md5(row_to_json(t)::text), '' "
        "ORDER BY md5(row_to_json(t)::text)), '')) FROM ("
        "SELECT * FROM recall_generations "
        "ORDER BY tenant_id, generation_id LIMIT %s) t"
    ),
}


@dataclass(frozen=True)
class ChecksumPolicy:
    """Select the restore checksum coverage and its bounded work budget."""

    mode: str
    max_rows_per_table: int | None


def _checksum_policy() -> ChecksumPolicy:
    mode = os.environ.get("RECALL_RESTORE_CHECKSUM_MODE", "bounded").strip().lower()
    if mode == "full":
        return ChecksumPolicy(mode="full", max_rows_per_table=None)
    if mode != "bounded":
        raise RuntimeError("RECALL_RESTORE_CHECKSUM_MODE must be bounded or full")

    raw_limit = os.environ.get("RECALL_RESTORE_CHECKSUM_LIMIT", "10000").strip()
    try:
        limit = int(raw_limit)
    except ValueError as exc:
        raise RuntimeError("RECALL_RESTORE_CHECKSUM_LIMIT must be an integer") from exc
    if not 1 <= limit <= 1_000_000:
        raise RuntimeError("RECALL_RESTORE_CHECKSUM_LIMIT must be between 1 and 1000000")
    return ChecksumPolicy(mode="bounded", max_rows_per_table=limit)


def _validation_conninfo(dsn: str) -> dict[str, str]:
    from psycopg import ProgrammingError
    from psycopg.conninfo import conninfo_to_dict

    try:
        params = {name: str(value) for name, value in conninfo_to_dict(dsn).items() if value is not None}
    except ProgrammingError:
        raise RuntimeError(
            "RECALL_RESTORE_VALIDATION_DSN must be valid PostgreSQL connection info"
        ) from None
    if params.get("hostaddr") or params.get("service") or os.getenv("PGHOSTADDR") or os.getenv("PGSERVICE"):
        raise RuntimeError("restore validation must use the restored writer without connection overrides")
    port = params.get("port")
    if port not in (None, "", "{port}") and not _is_postgres_port(port):
        raise RuntimeError("RECALL_RESTORE_VALIDATION_DSN must name a valid PostgreSQL port")
    return params


def _is_postgres_port(port: str) -> bool:
    digits = port.lstrip("0")
    return digits.isascii() and digits.isdecimal() and len(digits) <= 5 and int(digits) <= 65535


def _validation_dsn_template() -> str:
    template = os.environ.get("RECALL_RESTORE_VALIDATION_DSN", "").strip()
    if not template:
        raise RuntimeError(
            "RECALL_RESTORE_VALIDATION_DSN is required for a successful restore drill"
        )
    if "{host}" not in template or _validation_conninfo(template).get("host") != "{host}":
        raise RuntimeError(
            "RECALL_RESTORE_VALIDATION_DSN must contain {host} as its sole PostgreSQL host"
        )
    return template


def _validation_dsn(cluster: dict[str, object]) -> str:
    """Bind the validation credential to the endpoint returned for this restore."""
    from psycopg.conninfo import make_conninfo

    template = _validation_dsn_template()
    endpoint = str(cluster.get("endpoint") or "").strip()
    if not endpoint or "," in endpoint:
        raise RuntimeError("restored cluster did not publish a writer endpoint")
    port = str(cluster.get("port", 5432))
    if not _is_postgres_port(port):
        raise RuntimeError("restored cluster did not publish a valid writer port")
    dsn = template.replace("{host}", endpoint).replace("{port}", port)
    params = _validation_conninfo(dsn)
    configured_port = params.get("port")
    if params.get("host") != endpoint or (
        configured_port and configured_port.lstrip("0") != port.lstrip("0")
    ):
        raise RuntimeError("restore validation connection does not match the restored writer")
    return dsn if configured_port else make_conninfo(dsn, port=port)


def _exit_on_sigterm() -> Any:
    """Turn SIGTERM into SystemExit on the main thread and return the handler it replaced.

    ECS stops a task with SIGTERM, whose default action skips `finally`; exiting instead runs the
    drill's cleanup. Returns None, changing nothing, off the main thread, where Python refuses to
    install a handler.
    """
    if threading.current_thread() is not threading.main_thread():
        return None
    return signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))


#: A drill normally finishes within two hours; a drill-tagged cluster this old was left by a
#: stopped drill whose cleanup could not finish.
_STALE_DRILL_AGE = timedelta(hours=6)


def _reap_stale_drills(manager: Any, prefix: str) -> list[dict[str, object]]:
    """Delete drill clusters earlier stopped drills left behind, recording each outcome.

    One cluster that cannot be deleted must not stop every later drill, so a failure is recorded
    in the receipt and the next cluster is tried.
    """
    reaped: list[dict[str, object]] = []
    try:
        stale = manager.stale_drill_clusters(prefix, older_than=datetime.now(UTC) - _STALE_DRILL_AGE)
    except Exception as exc:  # BROAD-CATCH: fail-open, the next drill lists again
        return [{"result": "list_failed", "error": type(exc).__name__}]
    for cluster in stale:
        identifier = str(cluster["cluster_identifier"])
        try:
            for instance in cluster.get("instances") or []:
                manager.delete_instance(str(instance), confirmation="DELETE_RESTORE_DRILL_INSTANCE")
            manager.delete_cluster(identifier, confirmation="DELETE_RESTORE_DRILL_CLUSTER")
            reaped.append({"cluster_identifier": identifier, "result": "deleted"})
        except Exception as exc:  # BROAD-CATCH: fail-open, the next drill retries this cluster
            reaped.append(
                {"cluster_identifier": identifier, "result": "failed", "error": type(exc).__name__}
            )
    return reaped


def _required_env(name: str, purpose: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required for {purpose}")
    return value


def _expected_checksums() -> dict[str, str] | None:
    raw = os.environ.get("RECALL_RESTORE_EXPECTED_CHECKSUMS", "").strip()
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("RECALL_RESTORE_EXPECTED_CHECKSUMS must be a JSON object") from exc
    if not isinstance(value, dict) or not all(
        isinstance(key, str)
        and isinstance(item, str)
        and key in _CHECKSUM_TABLES
        for key, item in value.items()
    ):
        raise RuntimeError(
            f"restore checksum keys must be among {', '.join(sorted(_CHECKSUM_TABLES))}"
        )
    if any(re.fullmatch(r"[0-9a-f]{32}", digest) is None for digest in value.values()):
        raise RuntimeError("restore checksum values must be 32 lowercase hexadecimal characters")
    return value


def _checksum_provider(
    expected: dict[str, str],
    *,
    policy: ChecksumPolicy | None = None,
    durations_ms: dict[str, float] | None = None,
) -> Callable[[Connection], dict[str, str]]:
    selected_policy = policy or ChecksumPolicy(mode="full", max_rows_per_table=None)

    def checksum(connection: Connection) -> dict[str, str]:
        result: dict[str, str] = {}
        for table in expected:
            started = monotonic()
            with connection.cursor() as cursor:
                if selected_policy.mode == "bounded":
                    cursor.execute(
                        _BOUNDED_CHECKSUM_QUERIES[table],
                        (selected_policy.max_rows_per_table,),
                    )
                else:
                    cursor.execute(_CHECKSUM_QUERIES[table])
                row = cursor.fetchone()
            result[table] = str(row[0] if row else "")
            if durations_ms is not None:
                durations_ms[table] = round((monotonic() - started) * 1000, 3)
        return result

    return checksum


def _calibration_check(dsn: str, tenant: str, generation: str) -> Callable[[object], bool]:
    def check(_connection: object) -> bool:
        from recall.calibration_v2 import CalibrationRepository, CalibrationStatus

        resolution = CalibrationRepository(dsn, tenant, actor="restore-drill").resolve(generation)
        return resolution.status is CalibrationStatus.CERTIFIED

    return check


@dataclass(frozen=True)
class _DrillSettings:
    """Every setting a drill needs, read before anything is created."""

    source: str
    target: str
    instance: str
    drill_prefix: str
    subnet_group: str
    kms_key_id: str
    instance_class: str
    security_group_ids: list[str]
    expected_checksums: dict[str, str]
    checksum_policy: ChecksumPolicy
    schema_version: str
    expected_generation: str
    expected_role: str
    tenant: str
    representative_chunk_id: str


def _drill_settings() -> _DrillSettings:
    """Read and check every drill setting, so a misconfigured drill fails before any restore."""
    source = os.environ["RECALL_RESTORE_SOURCE_CLUSTER"]
    target = os.environ.get(
        "RECALL_RESTORE_TARGET_CLUSTER", f"{source}-drill-{uuid.uuid4().hex[:10]}"
    )
    instance = os.environ.get("RECALL_RESTORE_TARGET_INSTANCE", f"{target}-writer")
    drill_prefix = f"{source}-drill-"
    if not target.startswith(drill_prefix) or not instance.startswith(drill_prefix):
        raise RuntimeError(
            f"restore drill targets must be named {drill_prefix}*; "
            "cleanup deletes them and must never reach a serving resource"
        )
    subnet_group = os.environ["RECALL_RESTORE_SUBNET_GROUP"]
    kms_key_id = os.environ["RECALL_RESTORE_KMS_KEY_ID"]
    instance_class = os.environ["RECALL_RESTORE_INSTANCE_CLASS"]
    security_group_ids = [
        item.strip()
        for item in _required_env(
            "RECALL_RESTORE_SECURITY_GROUP_IDS", "network access to the restored cluster"
        ).split(",")
        if item.strip()
    ]
    if not security_group_ids:
        raise RuntimeError("RECALL_RESTORE_SECURITY_GROUP_IDS must name at least one security group")
    _validation_dsn_template()
    expected_checksums = _expected_checksums()
    checksum_policy = _checksum_policy()
    schema_version = _required_env("RECALL_RESTORE_SCHEMA_VERSION", "restore validation")
    expected_generation = _required_env(
        "RECALL_RESTORE_EXPECTED_GENERATION", "tenant generation validation"
    )
    expected_role = _required_env("RECALL_RESTORE_EXPECTED_ROLE", "serving role validation")
    if expected_checksums is None or set(expected_checksums) != _CHECKSUM_TABLES:
        raise RuntimeError(
            "RECALL_RESTORE_EXPECTED_CHECKSUMS must contain both restore table checksums"
        )
    tenant = _required_env("RECALL_RESTORE_TENANT", "tenant scoped restore validation")
    representative_chunk_id = _required_env(
        "RECALL_RESTORE_REPRESENTATIVE_CHUNK_ID", "representative retrieval validation"
    )
    _smoke_timeout_seconds()
    return _DrillSettings(
        source=source,
        target=target,
        instance=instance,
        drill_prefix=drill_prefix,
        subnet_group=subnet_group,
        kms_key_id=kms_key_id,
        instance_class=instance_class,
        security_group_ids=security_group_ids,
        expected_checksums=expected_checksums,
        checksum_policy=checksum_policy,
        schema_version=schema_version,
        expected_generation=expected_generation,
        expected_role=expected_role,
        tenant=tenant,
        representative_chunk_id=representative_chunk_id,
    )


def _validate_restore(
    dsn: str, settings: _DrillSettings
) -> tuple[RestoreValidation, dict[str, float]]:
    """Validate the restored database, raising when it fails; return it and the checksum timings."""
    import psycopg

    expected_checksums = settings.expected_checksums
    with psycopg.connect(dsn, connect_timeout=10, autocommit=True) as connection:
        checksum_durations_ms: dict[str, float] = {}
        validation = validate_restored_database(
            connection,
            expected_schema_version=settings.schema_version,
            expected_tenant=settings.tenant,
            expected_generation=settings.expected_generation,
            expected_role=settings.expected_role,
            representative_chunk_id=settings.representative_chunk_id,
            expected_checksums=expected_checksums,
            checksum_provider=(
                _checksum_provider(
                    expected_checksums,
                    policy=settings.checksum_policy,
                    durations_ms=checksum_durations_ms,
                )
                if expected_checksums
                else None
            ),
            calibration_check=_calibration_check(
                dsn, settings.tenant, settings.expected_generation
            ),
        )
    if not validation.passed:
        raise RuntimeError(f"restore validation failed: {', '.join(validation.failures)}")
    return validation, checksum_durations_ms


def _delete_drill_resources(
    manager: Any, settings: _DrillSettings, *, created: bool, instance_created: bool
) -> None:
    """Delete the drill instance and cluster that exist, the cluster even if the instance fails."""
    if instance_created:
        try:
            manager.delete_instance(settings.instance, confirmation="DELETE_RESTORE_DRILL_INSTANCE")
        finally:
            if created:
                manager.delete_cluster(settings.target, confirmation="DELETE_RESTORE_DRILL_CLUSTER")
    elif created:
        manager.delete_cluster(settings.target, confirmation="DELETE_RESTORE_DRILL_CLUSTER")


def run() -> dict[str, object]:
    """Restore, validate and delete one drill copy of the source cluster, then print a receipt.

    Every required setting is read before the restore is started, so a misconfigured drill fails
    without creating a cluster. Targets must carry the ``<source>-drill-`` prefix, which is the
    only name the drill task role may delete.
    """
    settings = _drill_settings()
    target = settings.target
    manager = BackupManager(region=os.environ.get("RECALL_AWS_REGION"))
    previous_sigterm = _exit_on_sigterm()
    created = False
    instance_created = False
    try:
        reaped = _reap_stale_drills(manager, settings.drill_prefix)
        result = manager.restore_pitr(
            settings.source,
            target,
            subnet_group_name=settings.subnet_group,
            kms_key_id=settings.kms_key_id,
            vpc_security_group_ids=settings.security_group_ids,
            tags=[DRILL_TAG],
            confirmation="RESTORE_NEW_CLUSTER",
        )
        created = True
        manager.wait_for_cluster_available(target)
        manager.create_restore_instance(
            target,
            settings.instance,
            instance_class=settings.instance_class,
            subnet_group_name=settings.subnet_group,
        )
        instance_created = True
        restored_writer = manager.wait_for_instance_available(settings.instance)
        dsn = _validation_dsn(restored_writer)
        validation, checksum_durations_ms = _validate_restore(dsn, settings)
        application_smoke = run_application_smoke(
            dsn=dsn,
            tenant=settings.tenant,
            expected_generation=settings.expected_generation,
            representative_chunk_id=settings.representative_chunk_id,
        )
        receipt = {
            "drill": True,
            "source": settings.source,
            "target": target,
            "restore": result,
            "reaped_stale_drills": reaped,
            "validation": validation.to_dict(),
            "checksum_validation": {
                "mode": settings.checksum_policy.mode,
                "max_rows_per_table": settings.checksum_policy.max_rows_per_table,
                "durations_ms": checksum_durations_ms,
            },
            "application_smoke": application_smoke,
        }
    finally:
        try:
            _delete_drill_resources(
                manager, settings, created=created, instance_created=instance_created
            )
        finally:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
    print(json.dumps(receipt, sort_keys=True, default=str))
    return receipt


if __name__ == "__main__":
    run()
