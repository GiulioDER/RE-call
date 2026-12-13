"""``recall observations`` lists a tenant's fact observations or removes one; ``recall observe``
measures one on the owner's workstation.

Observations are recorded only by `recall_observe_fact`: from a probe the serving host runs, or
from the text `recall observe <id>` signs after running a probe of the owner's local registry
(`recall.fact_probes`). `recall observe` opens no store and records nothing itself. `remove`
appends a `removed` row naming the observation, which undoes everything it caused: a fact it
refuted is listed again, and a claim it refused may be applied (`recall.fact_observations`).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime

from recall.fact_observations import (
    OBSERVATION_TABLE,
    Observation,
    ObservationStore,
    PostgresObservationStore,
    SQLiteObservationStore,
    live,
    removal,
    sqlite_observation_rows,
)
from recall.fact_probes import (
    ProbeError,
    capture,
    load_registry,
    local_key,
    local_registry,
    read_key,
    sign,
)


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "observations",
        help="list the fact observations probes recorded, or remove one",
        description=(
            "List the tenant's fact observations (each made by recall_observe_fact running an "
            "operator-registered probe), or remove one, which restores every fact it refuted."
        ),
    )
    parser.set_defaults(_opens_db=True, func=_cmd_observations)
    commands = parser.add_subparsers(dest="observations_command", required=True)
    commands.add_parser("list", help="print every observation row, live and removed, as JSON")
    remove = commands.add_parser("remove", help="take one observation back")
    remove.add_argument("observation_id")
    remove.add_argument("--writer", default="cli", help="recorded on the removal row")
    observe = sub.add_parser(
        "observe",
        help="run a probe of ~/.recall/probes.toml and print the signed observation",
        description=(
            "Run the probe registered under PROBE_ID in ~/.recall/probes.toml, parse its output, "
            "and print the observation signed with ~/.recall/probe.key. Pass the signed text to "
            "recall_observe_fact(signed=...) to record it. Opens no store."
        ),
    )
    observe.add_argument("probe_id")
    observe.set_defaults(_opens_db=False, func=_cmd_observe)


def _cmd_observe(args: argparse.Namespace) -> None:
    now = datetime.now(UTC)
    try:
        probe = load_registry(local_registry()).get(args.probe_id)
        if probe is None:
            raise ProbeError(f"probe {args.probe_id!r} is not in {local_registry()}")
        key = read_key(local_key())
        observation = capture(
            probe, now=now, writer="recall observe", session_id=f"pid_{os.getpid()}",
            provenance="captured-local",
        )
    except ProbeError as exc:
        raise SystemExit(f"observe: {exc}; nothing was signed") from exc
    print(json.dumps({"observation": observation.to_payload(), "signed": sign(observation, key)},
                     ensure_ascii=False, indent=2, sort_keys=True))


def _cmd_observations(args: argparse.Namespace) -> None:
    from recall.lite import is_lite_dsn

    if args.observations_command == "list":
        rows = _list(args) if not is_lite_dsn(args.dsn) else _list_lite(args)
        current = {row.observation_id for row in live(rows)}
        print(json.dumps({
            "tenant_id": args.tenant,
            "observations": [
                {**row.to_payload(), "row_kind": row.row_kind, "target_id": row.target_id,
                 "live": row.observation_id in current}
                for row in rows
            ],
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if is_lite_dsn(args.dsn):
        from recall.cli_commands.provenance_cmd import _lite_target, _open_lite

        _path, meta, _tables = _lite_target(args)
        with _open_lite(args, int(meta["dim"])) as store:
            _remove(args, SQLiteObservationStore(store))
        return
    _remove(args, PostgresObservationStore(args.dsn, tenant_id=args.tenant))


def _list(args: argparse.Namespace) -> tuple[Observation, ...]:
    return PostgresObservationStore(args.dsn, tenant_id=args.tenant).rows()


def _list_lite(args: argparse.Namespace) -> tuple[Observation, ...]:
    """Read observations from the existing Lite schema."""
    from recall.cli_commands.provenance_cmd import _lite_fact_snapshot, _lite_target

    path, meta, tables = _lite_target(args)
    if OBSERVATION_TABLE not in tables or meta.get("tenant") != args.tenant:
        return ()
    with _lite_fact_snapshot(path, args, "observations list") as (conn, snapshot_tables):
        if OBSERVATION_TABLE not in snapshot_tables:
            return ()
        return sqlite_observation_rows(conn.execute, args.tenant)


def _remove(args: argparse.Namespace, table: ObservationStore) -> None:
    rows = table.rows()
    current = {row.observation_id: row for row in live(rows)}
    target = current.get(args.observation_id)
    if target is None:
        known = any(row.observation_id == args.observation_id for row in rows)
        raise SystemExit(
            f"observations remove: {args.observation_id} is "
            + ("already removed" if known else f"not an observation of tenant {args.tenant!r}")
            + "; nothing was written"
        )
    row = table.append(removal(target, writer=args.writer, now=datetime.now(UTC)))
    print(json.dumps({"removed": target.observation_id, "removal_id": row.observation_id},
                     ensure_ascii=False, indent=2, sort_keys=True))
