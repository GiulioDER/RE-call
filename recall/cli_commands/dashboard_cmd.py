"""`recall dashboard`: a local page to review supersession proposals and agent reports.

The memo pages are filesystem only, like `recall rewrite`: they read and write the memo files under
`--root` and their `.recall` sidecar, and never call a model (arbiter proposals are read from its
cache). The database pages use a DSN named by `--db-dsn-file` or read a SQLite store selected by
`--serving-dsn`, `RECALL_SERVING_DSN`, or `RECALL_DSN`, in that order. The database session is
read-only. PostgreSQL requires the DSN file for its
SELECT-only role; `--tunnel HOST` opens an SSH forward to it for the life of the command.
It serves on 127.0.0.1 only, and the session starts from the one link it prints.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.dashboard.db import DashboardDB

DEFAULT_PORT = 8765
DEFAULT_TUNNEL_PORTS = "55433:5432"
TUNNEL_WAIT_SECONDS = 15.0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "dashboard",
        help="open a local page to review supersession proposals and agent stale reports",
        description=(
            "Serve a review page on this machine only. Accepting a claim writes `supersedes:` "
            "into the newer memo, exactly as `recall rewrite apply` does; rejecting records it "
            "so it is not proposed again. Memo review calls no model. "
            "Optional database and SSH features can connect to their configured hosts."
        ),
    )
    parser.add_argument(
        "--root",
        default=os.environ.get("RECALL_INDEX_ROOT"),
        help="the memo directory to review (default: RECALL_INDEX_ROOT, else the current directory)",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"local port (default {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="print the link without opening a browser")
    parser.add_argument(
        "--db-dsn-file",
        default=os.environ.get("RECALL_DASHBOARD_DSN_FILE", ""),
        help="a file holding the corpus database DSN, ideally for a SELECT-only role "
        "(default: RECALL_DASHBOARD_DSN_FILE). Without it, a SQLite store is selected by "
        "--serving-dsn, then RECALL_SERVING_DSN, then RECALL_DSN. PostgreSQL requires the file.",
    )
    parser.add_argument(
        "--tunnel",
        default=os.environ.get("RECALL_DASHBOARD_TUNNEL", ""),
        help="an ssh host to forward the database port from, for the life of this command "
        "(default: RECALL_DASHBOARD_TUNNEL)",
    )
    parser.add_argument(
        "--tunnel-ports",
        default=os.environ.get("RECALL_DASHBOARD_TUNNEL_PORTS", DEFAULT_TUNNEL_PORTS),
        help="LOCAL:REMOTE ports for --tunnel, both on the loopback "
        f"(default: RECALL_DASHBOARD_TUNNEL_PORTS, else {DEFAULT_TUNNEL_PORTS})",
    )
    parser.add_argument(
        "--config-host",
        default=os.environ.get("RECALL_DASHBOARD_CONFIG_HOST", ""),
        help="an ssh host whose RE-call server configuration the Configuration page also shows, "
        "redacted on that host before it is sent (default: RECALL_DASHBOARD_CONFIG_HOST)",
    )
    parser.add_argument(
        "--config-command",
        default=os.environ.get("RECALL_DASHBOARD_CONFIG_COMMAND", ""),
        help="the shell command run on --config-host to print the report, e.g. one that loads the "
        "server's environment first (default: RECALL_DASHBOARD_CONFIG_COMMAND, else "
        "'python3 -m recall_mcp.config_report --json')",
    )
    parser.add_argument(
        "--reports-tenant",
        action="append",
        default=None,
        metavar="TENANT",
        help="a tenant whose agent stale reports belong to this folder's review queue; repeat for "
        "more (default: the SQLite file's tenant, else default). "
        "Reports filed in any other tenant are not shown.",
    )
    parser.add_argument(
        "--tenants",
        default=os.environ.get("RECALL_DASHBOARD_TENANTS", ""),
        metavar="NAME[=LABEL],...",
        help="your main tenants, listed first in the corpus picker and switch, each with an optional "
        "label, e.g. 'memory,code-gen=code' (default: RECALL_DASHBOARD_TENANTS, else none: every "
        "tenant is listed by name, the default one first)",
    )
    parser.set_defaults(func=_cmd_dashboard)


def _parse_tenants(spec: str) -> tuple[tuple[str, str], ...]:
    """`memory,code-gen=code` as `(('memory', 'memory'), ('code-gen', 'code'))`; a bad name stops the command."""
    from recall.dashboard.server import TENANT_NAME

    pinned: list[tuple[str, str]] = []
    for item in (part.strip() for part in spec.split(",")):
        if not item:
            continue
        name, _, label = (piece.strip() for piece in item.partition("="))
        if not TENANT_NAME.fullmatch(name) or any(name == seen for seen, _ in pinned):
            print(f"recall dashboard: --tenants {item!r} is not a tenant name, or names one twice", file=sys.stderr)
            raise SystemExit(2)
        pinned.append((name, label or name))
    return tuple(pinned)


def _cmd_dashboard(args: argparse.Namespace) -> None:
    from recall.dashboard.server import DEFAULT_TENANT, DashboardApp, serve

    root = Path(args.root or ".").resolve()
    if not root.is_dir():
        print(f"recall dashboard: {root} is not a directory", file=sys.stderr)
        raise SystemExit(2)
    if not 1 <= args.port <= 65535:
        print(f"recall dashboard: --port {args.port} is not a port", file=sys.stderr)
        raise SystemExit(2)
    reports_tenants = tuple(name.strip() for name in args.reports_tenant or (DEFAULT_TENANT,))
    for tenant in reports_tenants:
        if not tenant:  # a bound parameter, so any name is safe to ask for; an empty one is a mistake
            print("recall dashboard: --reports-tenant needs a tenant name", file=sys.stderr)
            raise SystemExit(2)
    pinned_tenants = _parse_tenants(args.tenants)
    db = (
        _database(args.db_dsn_file, explicit_dsn=args.dsn)
        if getattr(args, "dsn_given", False)
        else _database(args.db_dsn_file)
    )
    default_tenant = DEFAULT_TENANT
    recover_lite_tenant = False
    if db is not None and db.lite:
        # A lite store is one local file: no tunnel, and its own tenant is the one to show.
        from recall.dashboard.db import DatabaseUnavailable
        from recall.dashboard.lite_db import file_tenant

        if args.tunnel:
            print("recall dashboard: --tunnel is for a remote database; a lite store is a local file", file=sys.stderr)
            raise SystemExit(2)
        try:
            default_tenant = file_tenant(db.dsn) or DEFAULT_TENANT
        except DatabaseUnavailable as exc:
            recover_lite_tenant = True
            print(f"recall dashboard: {exc}; the database pages will say so until it exists", flush=True)
        if args.reports_tenant is None:
            reports_tenants = (default_tenant,)
    tunnel = _open_tunnel(args.tunnel, args.tunnel_ports) if args.tunnel else None
    server = None
    try:
        if args.config_host.startswith("-") or any(c.isspace() for c in args.config_host):
            print(f"recall dashboard: --config-host {args.config_host!r} is not a host", file=sys.stderr)
            raise SystemExit(2)
        app = DashboardApp(
            root, port=args.port, db=db, reports_tenants=reports_tenants, project_root=Path.cwd(),
            config_host=args.config_host, config_command=args.config_command, default_tenant=default_tenant,
            recover_lite_tenant=recover_lite_tenant, auto_reports_tenant=args.reports_tenant is None,
            pinned_tenants=pinned_tenants,
        )
        try:
            server = serve(app)
        except OSError as exc:
            print(
                f"recall dashboard: cannot listen on 127.0.0.1:{args.port}: {exc}\n"
                f"Another dashboard may already be running on that port: stop it (Ctrl+C in its window), "
                "or choose an available port and pass it with --port.",
                file=sys.stderr,
            )
            raise SystemExit(2) from exc
        url = f"http://127.0.0.1:{args.port}/?token={app.token}"
        print(f"Reviewing {root}", flush=True)
        if db is not None and db.lite:
            print(f"Database: lite store {db.dsn[len('sqlite:///'):]}, read-only", flush=True)
        else:
            print(f"Database: {'read-only, from ' + args.db_dsn_file if db else 'not configured (memo pages only)'}", flush=True)
        print(f"Open: {url}", flush=True)
        print("This link is the session key for this run. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
    finally:
        try:
            if server is not None:
                server.server_close()
        finally:
            _stop_tunnel(tunnel)


def _database(dsn_file: str, *, explicit_dsn: str | None = None) -> DashboardDB | None:
    """Use a DSN file first, then an explicitly selected or environment-configured SQLite store.

    The dashboard reads PostgreSQL through a SELECT-only role named in a file; it never uses the
    general serving credential for those reads.
    """
    from recall.dashboard.db import DashboardDB
    from recall.dsn_security import require_secure_dsn
    from recall.lite import is_lite_dsn

    if not dsn_file:
        if explicit_dsn is not None:
            if not is_lite_dsn(explicit_dsn):
                print(
                    "recall dashboard: --serving-dsn selects SQLite only; PostgreSQL requires --db-dsn-file",
                    file=sys.stderr,
                )
                raise SystemExit(2)
            return DashboardDB(explicit_dsn)
        dsn = os.environ.get("RECALL_SERVING_DSN") or os.environ.get("RECALL_DSN") or ""
        return DashboardDB(dsn) if is_lite_dsn(dsn) else None

    path = Path(dsn_file).expanduser()
    try:
        dsn = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        print(f"recall dashboard: --db-dsn-file {str(path)!r} must be UTF-8", file=sys.stderr)
        raise SystemExit(2) from None
    except OSError as exc:
        print(f"recall dashboard: cannot read --db-dsn-file {path}: {exc.strerror}", file=sys.stderr)
        raise SystemExit(2) from exc
    if not dsn:
        print(f"recall dashboard: --db-dsn-file {path} is empty", file=sys.stderr)
        raise SystemExit(2)
    if not is_lite_dsn(dsn):
        try:
            require_secure_dsn(dsn)
        except PermissionError as exc:
            print(f"recall dashboard: --db-dsn-file {path} is refused: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
    return DashboardDB(dsn)


def _parse_ports(spec: str) -> tuple[int, int]:
    local, sep, remote = spec.partition(":")
    diagnostic = f"recall dashboard: --tunnel-ports {spec!r} is not LOCAL:REMOTE"
    if not sep or not local.isdigit() or not remote.isdigit():
        print(diagnostic, file=sys.stderr)
        raise SystemExit(2)
    try:
        pair = int(local), int(remote)
    except ValueError as exc:
        print(diagnostic, file=sys.stderr)
        raise SystemExit(2) from exc
    if not all(1 <= port <= 65535 for port in pair):
        print(f"recall dashboard: --tunnel-ports {spec!r} names a port out of range", file=sys.stderr)
        raise SystemExit(2)
    return pair


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _stop_tunnel(process: subprocess.Popen[bytes] | None) -> None:
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _open_tunnel(host: str, ports: str) -> subprocess.Popen[bytes] | None:
    """Forward 127.0.0.1:LOCAL to the host's 127.0.0.1:REMOTE; reuse a forward already listening."""
    local, remote = _parse_ports(ports)
    if host.startswith("-"):
        print(f"recall dashboard: --tunnel {host!r} is not a host", file=sys.stderr)
        raise SystemExit(2)
    if _port_open(local):
        print(f"Tunnel: 127.0.0.1:{local} already answers; using it as is", flush=True)
        return None
    command = ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
               "-L", f"127.0.0.1:{local}:127.0.0.1:{remote}", host]
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    except OSError as exc:
        print(f"recall dashboard: could not start ssh: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    handed_off = False
    try:
        deadline = time.monotonic() + TUNNEL_WAIT_SECONDS
        while time.monotonic() < deadline:
            if process.poll() is not None:
                print(f"recall dashboard: ssh to {host} exited with {process.returncode}; the tunnel did not open", file=sys.stderr)
                raise SystemExit(2)
            if _port_open(local):
                print(f"Tunnel: 127.0.0.1:{local} -> {host}:{remote}", flush=True)
                handed_off = True
                return process
            time.sleep(0.2)
        print(f"recall dashboard: the tunnel to {host} did not open within {TUNNEL_WAIT_SECONDS:.0f}s", file=sys.stderr)
        raise SystemExit(2)
    finally:
        if not handed_off:
            _stop_tunnel(process)
