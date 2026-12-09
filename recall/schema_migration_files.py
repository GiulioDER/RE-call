"""Load and render the packaged PostgreSQL migration files."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import resources

from recall.db_constants import DEFAULT_TENANT, TENANT_GUC
from recall.errors import RecallError

_MIGRATION_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
_INDEX_MARKER = re.compile(r"^-- recall:concurrent-index ([A-Za-z_][A-Za-z0-9_]*)$", re.MULTILINE)


class SchemaError(RuntimeError, RecallError):
    """Base class for a schema state that prevents safe service."""


class MigrationChecksumMismatch(SchemaError):
    """A committed or previously-applied migration changed bytes."""


@dataclass(frozen=True)
class Migration:
    version: str
    filename: str
    checksum: str
    sql: str
    transactional: bool
    concurrent_index: str | None


def _migration_root() -> resources.abc.Traversable:
    return resources.files("recall.migrations")


def load_migrations() -> tuple[Migration, ...]:
    """Load migrations and verify their bytes against the committed manifest."""
    root = _migration_root()
    expected_raw = json.loads(root.joinpath("checksums.json").read_text(encoding="utf-8"))
    if not isinstance(expected_raw, dict):
        raise MigrationChecksumMismatch("migration checksum manifest must be a JSON object")
    expected = {str(k): str(v) for k, v in expected_raw.items()}
    sql_root = root.joinpath("sql")
    names = sorted(p.name for p in sql_root.iterdir() if _MIGRATION_NAME.fullmatch(p.name))
    if set(names) != set(expected):
        missing = sorted(set(names) - set(expected))
        extra = sorted(set(expected) - set(names))
        raise MigrationChecksumMismatch(
            f"migration manifest/file mismatch (unlisted={missing}, missing_files={extra})"
        )
    migrations: list[Migration] = []
    versions: set[str] = set()
    for name in names:
        data = sql_root.joinpath(name).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected[name]:
            raise MigrationChecksumMismatch(
                f"migration {name} checksum drift: committed {expected[name]}, actual {actual}"
            )
        version = name[:4]
        if version in versions:
            raise MigrationChecksumMismatch(f"duplicate migration version {version}")
        versions.add(version)
        sql = data.decode("utf-8")
        marker = _INDEX_MARKER.search(sql)
        transactional = sql.startswith("-- recall:transactional")
        if transactional == (marker is not None):
            raise MigrationChecksumMismatch(
                f"migration {name} must declare exactly one execution mode"
            )
        migrations.append(
            Migration(
                version=version,
                filename=name,
                checksum=actual,
                sql=sql,
                transactional=transactional,
                concurrent_index=marker.group(1) if marker else None,
            )
        )
    if not migrations:
        raise MigrationChecksumMismatch("no packaged migrations found")
    return tuple(migrations)


def _render(migration: Migration, table: str, dim: int) -> tuple[str, str | None]:
    substitutions = {
        "__RECALL_TABLE__": table,
        "__RECALL_DIM__": str(dim),
        "__RECALL_DEFAULT_TENANT__": DEFAULT_TENANT,
        "__RECALL_TENANT_GUC__": TENANT_GUC,
    }
    sql = migration.sql
    index = migration.concurrent_index
    for token, value in substitutions.items():
        sql = sql.replace(token, value)
        if index is not None:
            index = index.replace(token, value)
    return sql, index
