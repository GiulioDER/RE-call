"""The generated stack: one database, at the user's location, reachable from both worlds.

Every property here is one that, if wrong, produces two disconnected corpora for one user while
both surfaces report themselves healthy. That silence is the reason these are asserted rather than
eyeballed in a compose file.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from recall.wizard.stack import (
    DB_IMAGE,
    DB_VOLUME,
    DOCKERFILE_NAME,
    DB_INTERNAL_PORT,
    DB_MOUNT,
    StackSpec,
    add_tenant_services,
    choose_port,
    compose_document,
    container_dsn,
    host_dsn,
    write_compose,
)


def _spec(tmp_path: Path, **overrides: object) -> StackSpec:
    payload: dict[str, object] = {
        "data_root": tmp_path / "chosen by the user",
        "port": 5487,
        "tenants": ("myapp-docs", "myapp-code", "myapp-memory"),
        "env": {
            "myapp-docs": {
                "RECALL_DSN": host_dsn(5487),
                "RECALL_TENANT": "myapp-docs",
                "RECALL_ENV": "production",
                "RECALL_TRUST_MODE": "strict",
            },
            "myapp-code": {
                "RECALL_DSN": host_dsn(5487),
                "RECALL_TENANT": "myapp-code",
                "RECALL_ENV": "production",
                "RECALL_TRUST_MODE": "strict",
            },
            "myapp-memory": {
                "RECALL_DSN": host_dsn(5487),
                "RECALL_TENANT": "myapp-memory",
                "RECALL_TRUST_MODE": "development",
            },
        },
    }
    payload.update(overrides)
    return StackSpec(**payload)  # type: ignore[arg-type]


def test_the_database_publishes_a_host_port(tmp_path: Path) -> None:
    """Without this the wizard and the agent cannot reach the store the UI is filling.

    `docker-compose.desktop.yml` published NO ports, so its database was reachable only inside the
    compose network. That is the whole defect this module removes, and it failed silently: each
    surface was healthy and telling the truth about a different database.
    """
    document = compose_document(_spec(tmp_path))
    db = document["services"]["db"]  # type: ignore[index]

    # 🔁 Was `f"5487:{DB_INTERNAL_PORT}"`, and that omission was an exposure rather than a style
    # choice: Compose's short form with no host IP binds 0.0.0.0, so Docker Desktop published this
    # database — with the `recall:recall` credentials this project's README publishes — on every
    # interface of the Windows host. The comment justifying `RECALL_ALLOW_INSECURE_DSN` asserted
    # "the port that IS published is bound to loopback"; this is what makes that true.
    assert db["ports"] == [f"127.0.0.1:5487:{DB_INTERNAL_PORT}"]
    assert db["ports"][0].startswith("127.0.0.1:"), "the database must never bind every interface"


def test_the_database_lives_on_a_named_volume_not_the_users_directory(tmp_path: Path) -> None:
    """🔁 **This test asserted the opposite until 2026-08-19, and the measurement overturned it.**

    It read: "A bind mount, not a Docker-managed volume, so the user can find and back up their
    index." That is what the wizard promises everywhere else, and it is the requirement this
    module was built around. It does not survive contact with Docker Desktop on Windows, whose
    filesystem passthrough returns EINTR on writes that PostgreSQL treats as fatal:

        FATAL:  could not write to file "pg_wal/xlogtemp.1218": Interrupted system call
        LOG:  shutting down due to startup process failure

    The failure is INTERMITTENT. An earlier full install on the bind mount built, calibrated and
    certified both corpora; the next run died mid-flight. Intermittent WAL write failure is a
    corruption risk, not merely an availability one, so the index cannot live there — a promise
    about where files sit is not worth an index that is occasionally wrong.

    The user's directory keeps everything they need to see; only the database moved.
    """
    root = tmp_path / "chosen by the user"
    document = compose_document(_spec(tmp_path, data_root=root))
    db = document["services"]["db"]  # type: ignore[index]

    assert db["volumes"] == [f"{DB_VOLUME}:{DB_MOUNT}"]
    assert document["volumes"] == {DB_VOLUME: None}, (
        "a named volume must be declared at the top level or compose treats it as a bind path"
    )
    assert str(root) not in json.dumps(db), (
        "the database must not reference the user's directory at all; a stray path here is how a "
        "bind mount would creep back in"
    )


def test_every_database_image_names_the_debian_release_it_stays_on() -> None:
    """A moving tag that changes its Debian release changes the C library under an existing volume.

    tests/red_proofs.toml#wizard-database-image-follows-the-moving-tag
    """
    import yaml

    root = Path(__file__).resolve().parents[1]
    images = [DB_IMAGE] + [
        yaml.safe_load((root / name).read_text(encoding="utf-8"))["services"]["db"]["image"]
        for name in ("docker-compose.yml", "docker-compose.desktop.yml")
    ]
    assert [image.split("@")[0].rpartition("-")[2] for image in images] == ["bookworm"] * 3


def test_the_first_install_is_given_time_to_initdb(tmp_path: Path) -> None:
    """Without a start_period the FIRST `up --wait` of every new install fails.

    `initdb` runs before the first successful health check can pass, and it can outlast
    interval x retries. Measured on a fresh install: `dependency failed to start: container
    recall-...-db-1 is unhealthy`, with all three MCP services left at `created`, and a second
    `up` then working — which a user reads as an installer that broke and then fixed itself.
    """
    db = compose_document(_spec(tmp_path))["services"]["db"]  # type: ignore[index]
    health = db["healthcheck"]

    assert "start_period" in health, "initdb needs a grace period before failures count"
    assert health["start_period"].endswith("s")
    assert int(health["start_period"].rstrip("s")) >= 60


def test_the_mount_point_is_one_level_above_data(tmp_path: Path) -> None:
    """pg18 REFUSES `/var/lib/postgresql/data` and exits 1, measured.

    It wants a single mount one level up so `pg_upgrade --link` works across a version bump without
    crossing a mount boundary. Asserted because the wrong path looks equally plausible and fails
    only at runtime, on the user's machine, on their first install.
    """
    assert DB_MOUNT == "/var/lib/postgresql"
    assert not DB_MOUNT.endswith("/data")


def test_each_service_talks_to_the_database_over_the_compose_network(tmp_path: Path) -> None:
    """Same store, shorter path. The host DSN would not resolve inside the network at all."""
    document = compose_document(_spec(tmp_path))
    services = document["services"]  # type: ignore[index]

    for tenant in ("myapp-docs", "myapp-code", "myapp-memory"):
        env = services[f"recall-{tenant}"]["environment"]
        assert env["RECALL_DSN"] == container_dsn(), f"{tenant} must use the in-network address"
        assert "127.0.0.1" not in env["RECALL_DSN"], "a host address does not resolve in-network"
        assert env["RECALL_TENANT"] == tenant


def test_the_fact_writer_dsn_is_rewritten_for_the_compose_network(tmp_path: Path) -> None:
    fact_dsn = "postgresql://fact_writer:sec%40ret%3A42@127.0.0.1:5487/recall"
    env = {
        tenant: {
            **service_env,
            "RECALL_FACT_WRITE_DSN": fact_dsn,
        }
        for tenant, service_env in _spec(tmp_path).env.items()
    }
    document = compose_document(_spec(tmp_path, env=env))
    services = document["services"]  # type: ignore[index]

    for tenant in ("myapp-docs", "myapp-code", "myapp-memory"):
        service_env = services[f"recall-{tenant}"]["environment"]
        assert service_env["RECALL_FACT_WRITE_DSN"] == (
            "postgresql://fact_writer:sec%40ret%3A42@db:5432/recall"
        )
        assert "127.0.0.1" not in service_env["RECALL_FACT_WRITE_DSN"]


def test_the_trust_posture_comes_from_the_caller_not_from_here(tmp_path: Path) -> None:
    """One decision per tenant, applied to the agent's server and the UI's service alike.

    Recomputing it here would let the two drift, so that the same corpus is strict for the agent and
    relaxed for the UI, which is the kind of difference nobody notices until it matters.
    """
    document = compose_document(_spec(tmp_path))
    services = document["services"]  # type: ignore[index]

    assert services["recall-myapp-docs"]["environment"]["RECALL_TRUST_MODE"] == "strict"
    assert services["recall-myapp-docs"]["environment"]["RECALL_ENV"] == "production"
    # The uncalibrated one keeps development trust and no production routing.
    memory = services["recall-myapp-memory"]["environment"]
    assert memory["RECALL_TRUST_MODE"] == "development"
    assert "RECALL_ENV" not in memory


def test_one_service_per_tenant(tmp_path: Path) -> None:
    """Not a style choice. On unauthenticated stdio `_require` returns the server's own single
    store and IGNORES the requested tenant, so one server genuinely cannot serve two tenants."""
    document = compose_document(_spec(tmp_path))
    services = document["services"]  # type: ignore[index]

    assert set(services) == {"db", "recall-myapp-docs", "recall-myapp-code", "recall-myapp-memory"}


def test_a_relative_location_is_refused(tmp_path: Path) -> None:
    """It would resolve against whatever directory the installer ran from."""
    with pytest.raises(ValueError, match="data_root must be absolute"):
        _spec(tmp_path, data_root=Path("somewhere/relative"))


def test_a_tenant_without_an_environment_is_refused(tmp_path: Path) -> None:
    """Inventing one here would put the agent and the UI on different rules for one corpus."""
    with pytest.raises(ValueError, match="no environment for"):
        _spec(tmp_path, tenants=("myapp-docs", "myapp-unknown"))


def test_the_compose_file_is_json_and_survives_a_path_with_spaces(tmp_path: Path) -> None:
    """JSON is valid YAML and `docker compose` parses it, verified against the real binary.

    It is used here so `json.dumps` handles quoting: a Windows path containing a space is the
    normal case (`C:\\Users\\Given Name\\...`) and hand-built YAML gets it wrong.
    """
    path = tmp_path / "nested" / "docker-compose.recall.yml"
    root = tmp_path / "My Documents" / "RE-call data"
    write_compose(path, compose_document(_spec(tmp_path, data_root=root)))

    assert not list(path.parent.glob("*.tmp")), "no temporary may survive the write"
    assert b"\r\n" not in path.read_bytes(), "CRLF would rewrite every line on every platform"

    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["services"]["db"]["volumes"] == [f"{DB_VOLUME}:{DB_MOUNT}"]
    assert (path.parent / DOCKERFILE_NAME).exists(), (
        "the build stanza names a Dockerfile beside the compose file; writing one without the "
        "other produces a stack that cannot come up"
    )

    # 🔁 This used to assert the user's path appeared INSIDE the db volume line, which was the
    # point of the JSON quoting. The database moved to a named volume, so the document no longer
    # embeds that path anywhere — but the file is still WRITTEN to a directory with spaces in it,
    # which is the part that has to keep working, and JSON is still what keeps the write
    # deterministic and LF-only.
    assert "My Documents" in str(root) and str(root) not in path.read_text(encoding="utf-8")


def test_the_chosen_port_is_free_and_not_the_usual_postgres_one() -> None:
    """5432 collides with a user's own Postgres and with this repo's root compose.

    A collision does not fail at install time: compose reports a bind error, the stack half starts,
    and the first symptom is a query that cannot connect.
    """
    import socket

    port = choose_port()
    assert port != 5432
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        # No SO_REUSEADDR, for the same reason the implementation does not set it: with the flag,
        # this bind succeeds against a listening port and the assertion proves nothing.
        probe.bind(("127.0.0.1", port))  # free right now, which is what was claimed


def test_the_port_is_read_back_rather_than_rechosen(tmp_path: Path) -> None:
    """A re-install must not repoint the database out from under the UI and the agent.

    `runtime.json` names a compose file and the desktop UI connects through whatever that file
    publishes; the registered server block carries the host address directly. Re-choosing a free port on every run
    would silently break both, and the symptom is a UI showing an empty corpus rather than an error.
    """
    from recall.wizard.stack import existing_port

    path = tmp_path / "docker-compose.recall.yml"
    write_compose(path, compose_document(_spec(tmp_path, port=5501)))

    assert existing_port(path) == 5501


def test_an_absent_or_unreadable_compose_yields_no_port(tmp_path: Path) -> None:
    """Not an error: the caller chooses a fresh port and writes a correct file over it."""
    from recall.wizard.stack import existing_port

    assert existing_port(tmp_path / "nothing-here.yml") is None

    broken = tmp_path / "broken.yml"
    broken.write_text("{ not json", encoding="utf-8")
    assert existing_port(broken) is None


def test_run_headless_provisions_from_data_root_and_reuses_the_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The install path: no DSN in the config, a location instead, and a database at the end.

    Docker is stubbed so this runs everywhere, but the SEQUENCE is the real one and the assertions
    are on what a user would care about: the compose lands under their location, the DSN handed to
    everything downstream is the published port, and a SECOND run reuses that port instead of
    repointing the store out from under the UI.
    """
    import recall.wizard.headless as H
    from recall.desktop.profiles import profile_path as _default_profile_path
    from recall.wizard.stack import existing_port
    from tests.test_wizard_state import _CountingSpy, _config

    # Snapshot BEFORE anything runs, so the guard below compares against reality rather than
    # assuming the machine is pristine.
    _real = _default_profile_path()
    _real_profile_before = (_real.exists(), _real.stat().st_mtime_ns if _real.exists() else 0)

    started: list[tuple[Path, tuple[str, ...]]] = []
    waited: list[str] = []
    monkeypatch.setattr(
        H, "bring_up", lambda p, *, project_name, services=(), timeout=300.0: started.append((p, services))
    )
    monkeypatch.setattr(H, "wait_for_database", lambda dsn, **kw: waited.append(dsn))

    location = tmp_path / "My RE-call data"
    config = _config(tmp_path, dsn=None, migration_dsn=None, data_root=str(location))

    class _Recording(_CountingSpy):
        """Records the DSN the schema was applied with, which is the provisioned one or nothing."""

        schema_dsns: list[str] = []

        def apply_schema(self, dsn: str, *, dim: int) -> None:
            self.schema_dsns.append(dsn)

    spy = _Recording()
    spy.schema_dsns = []
    profile = tmp_path / "runtime.json"
    report = H.run_headless(config, services=spy, profile_path=profile)

    compose = location / H.COMPOSE_NAME
    assert compose.exists(), "the stack must be written under the user's own location"
    assert started and started[0][1] == ("db",), "only the database starts before the build"
    assert waited, "the published port must be polled; --wait does not prove it is usable"
    assert waited[0] == spy.schema_dsns[0], "everything downstream uses the provisioned address"
    assert report.ok is True
    assert profile.exists(), "the desktop profile is written where the CALLER said"

    from recall.desktop.profiles import profile_path as default_profile_path

    # 🔁 This asserted the real profile does not EXIST. That is a claim about the machine, not
    # about the test: anyone who has run the installer once has one, and the test then failed for a
    # reason unrelated to the code — which is exactly how it failed here, on a profile written by
    # this project's own clean-install run. Asserting it is UNCHANGED is strictly stronger: it
    # still catches this test writing the file, and it no longer fails when something else did.
    # The same defect was found in `tests/test_desktop.py` by four auditors and fixed the same way.
    real = default_profile_path()
    assert (real.exists(), real.stat().st_mtime_ns if real.exists() else 0) == _real_profile_before, (
        f"a test must never write the real user profile; this one changed {real}, pointing it at "
        f"a pytest temp directory. If you are diagnosing this, that ABSOLUTE PATH is the thing to "
        f"look at: the assertion compares its existence and mtime before and after, so it fires "
        f"only on a change made by this test, not on a machine that merely has a profile."
    )

    first_port = existing_port(compose)
    assert first_port is not None and f":{first_port}" in waited[0]

    # A re-install must NOT repoint the database: runtime.json names this compose file.
    H.run_headless(config, services=_CountingSpy(), profile_path=profile)
    assert existing_port(compose) == first_port, "a re-run must reuse the port it already published"


@pytest.mark.parametrize("storage", ["bind", "volume-name", "project-name", "unreadable"])
def test_reprovision_refuses_to_change_existing_database_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: str
) -> None:
    """DAT-001: refuse before writes or Docker can switch the served database.

    Red proof: beb08a605 _provision overwrote each incompatible compose file
    and invoked bring_up instead of returning ConfigRefusal.
    """
    import recall.wizard.headless as H
    from recall.wizard.corpora import default_plan
    from tests.test_wizard_state import _config

    root = tmp_path / "existing-stack"
    root.mkdir()
    config = _config(tmp_path, dsn=None, migration_dsn=None, data_root=str(root))
    document = compose_document(_spec(tmp_path, data_root=root,
                                      project_name=H.compose_project_for(root, config.project)))
    if storage == "bind":
        document["services"]["db"]["volumes"] = ["./database:/var/lib/postgresql/data"]
    elif storage == "volume-name":
        document["volumes"] = {"pgdata": {"name": "existing-database"}}
    elif storage == "project-name":
        document["name"] = "previous-project"
    compose = root / H.COMPOSE_NAME
    compose.write_text("unreadable" if storage == "unreadable" else json.dumps(document),
                       encoding="utf-8")
    dockerfile = root / DOCKERFILE_NAME
    dockerfile.write_text("existing dockerfile", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in (compose, dockerfile)}
    started: list[object] = []
    monkeypatch.setattr(H, "bring_up", lambda *args, **kwargs: started.append(args))
    monkeypatch.setattr(H, "wait_for_database", lambda *args, **kwargs: None)
    plan = default_plan(embedder="hashing", docs_root=config.docs_root,
                        code_root=config.code_root, memory_root=config.memory_root,
                        project=config.project)

    refusal = None
    try:
        H._provision(config, plan, None)
    except H.ConfigRefusal as exc:
        refusal = exc

    assert refusal is not None, "reprovisioning must not silently replace database storage"
    assert "storage" in str(refusal).lower()
    assert not started, "Docker must not start before the storage refusal"
    assert {p.name: p.read_bytes() for p in (compose, dockerfile)} == before


def test_choose_port_steps_past_a_busy_one() -> None:
    """The allow path for the search, so it cannot be satisfied by always returning the preferred."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        taken.bind(("127.0.0.1", 0))
        busy = taken.getsockname()[1]
        taken.listen(1)

        assert choose_port(busy) != busy, "a listening port must not be handed out"


def test_every_generated_service_can_pass_the_insecure_dsn_guard(tmp_path: Path) -> None:
    """Without this key the whole generated stack is inert, and nothing said so.

    `require_secure_dsn` refuses the built-in `recall:recall` credentials against any host it does
    not consider local, and the compose hostname `db` is not local by that test. So every service
    here exits 1 before connecting, for both commands the desktop runs inside them:
    `recall schema apply` and `python -m recall_mcp.server`. Demonstrated by running the CLI with
    exactly this DSN and no opt-out:

        PermissionError: refusing to start against postgresql://recall:***@db:5432/recall

    and after the fix the same command reaches `failed to resolve host 'db'`, which is the correct
    answer from OUTSIDE the compose network.

    The hand-written `docker-compose.desktop.yml` sets this on all four of its services, which is
    why the pre-wizard stack worked and the generated one did not. This test exists so the two
    cannot drift apart silently again.
    """
    document = compose_document(_spec(tmp_path))
    services = document["services"]
    assert isinstance(services, dict)

    for name, service in services.items():
        if name == "db":
            continue
        assert isinstance(service, dict)
        environment = service["environment"]
        assert isinstance(environment, dict)
        assert environment["RECALL_ALLOW_INSECURE_DSN"] == "1", (
            f"service {name} would refuse to start against {environment['RECALL_DSN']}"
        )


@pytest.mark.parametrize("prefix", ["", "async "], ids=["function", "async-function"])
def test_codec_guard_keeps_original_calls_and_excludes_generated_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """The old ast.walk rejects a deliberately unsafe mutant beside a safe original.

    Red proof targets the guard's source traversal, not subprocess decoding.
    Each node first exercises that false positive through the actual manifest-wide
    guard, then keeps controls for unsafe originals, unpaired ordinary definitions
    and a newly declared wheel package. No source assertion or package is skipped.
    """
    repository = tmp_path / "codec-repository"
    (repository / "tests").mkdir(parents=True)
    for package in ("recall", "extra_package"):
        (repository / package).mkdir()
    (repository / "pyproject.toml").write_text(
        '[tool.hatch.build.targets.wheel]\npackages = ["recall", "extra_package"]\n',
        encoding="utf-8",
    )
    monkeypatch.setitem(globals(), "__file__", str(repository / "tests/test_wizard_stack.py"))
    source = repository / "recall/runner.py"
    safe = 'subprocess.run(["fixture"], text=True, encoding="utf-8")'
    unsafe = 'subprocess.run(["fixture"], text=True)'
    original = f"import subprocess\n{prefix}def x_runner__mutmut_orig():\n    return {safe}\n"
    variant = f"{prefix}def x_runner__mutmut_1():\n    return {unsafe}\n"
    source.write_text(original + variant, encoding="utf-8")
    test_no_subprocess_call_decodes_with_the_platform_codec()

    source.write_text(original.replace(safe, unsafe) + variant, encoding="utf-8")
    with pytest.raises(AssertionError, match=r"recall[/\\]runner.py:3"):
        test_no_subprocess_call_decodes_with_the_platform_codec()
    source.write_text("import subprocess\n" + variant, encoding="utf-8")
    with pytest.raises(AssertionError, match=r"recall[/\\]runner.py"):
        test_no_subprocess_call_decodes_with_the_platform_codec()
    source.write_text(original + variant, encoding="utf-8")
    (repository / "extra_package/runner.py").write_text(
        f"import subprocess\ndef run():\n    return {unsafe}\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match=r"extra_package[/\\]runner.py"):
        test_no_subprocess_call_decodes_with_the_platform_codec()


def _shipped_calls(tree: ast.AST) -> list[ast.Call]:
    """Keep original bodies and ordinary definitions, excluding paired numbered mutants."""
    originals = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.endswith("__mutmut_orig")
    }
    pending = [tree]
    calls = []
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            base, marker, number = node.name.rpartition("__mutmut_")
            if (
                node.name.startswith(("x_", "xǁ"))
                and marker
                and number.isdecimal()
                and base + "__mutmut_orig" in originals
            ):
                continue
        if isinstance(node, ast.Call):
            calls.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return calls


def test_no_subprocess_call_decodes_with_the_platform_codec() -> None:
    """⛔ `text=True` without an explicit `encoding` fails SILENTLY on Windows.

    Verified 2026-08-19 on this machine, preferred encoding cp1252, feeding `b"ok\x8fend"` through
    `subprocess.run(..., capture_output=True, text=True)`:

        returned. rc = 0 | stdout = None | stderr = ''

    The `UnicodeDecodeError` is raised inside subprocess's reader THREAD and never reaches the
    caller. So a command that failed reports `exc.stderr or exc.stdout or ""` as an empty string and
    names no cause, and a command that succeeded reads as having produced no output at all — which
    is how `existing_port` and `existing_tenants` would decide a stack does not exist and provision
    a second one.

    0x8f is not exotic: it is a byte UTF-8 continuation sequences produce routinely, and Docker,
    git and LibreOffice all emit UTF-8. Asserted across the whole distribution rather than per call
    site, because the failure is in what a call site FORGETS, and a new one will forget it too.

    ⚠️ **The roots come from the wheel's own `packages` list, not from a literal here.** The first
    version walked `recall/` alone, which left `recall_mcp/` — shipped in the same wheel — outside a
    guard whose entire argument is that a NEW call site will forget the codec. A hardcoded root
    cannot notice a package being added; reading the manifest means the guard covers whatever is
    actually distributed. Same reasoning as `CLAUDE_CONFIG_SUBPATHS`, where two consumers read one
    list so they cannot drift apart. Gap reported by a peer session reviewing this check.
    """
    import tomllib

    repository = Path(__file__).resolve().parent.parent
    manifest = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))
    names = manifest["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert names, "the wheel declares no packages, so this guard would silently check nothing"

    sources: list[Path] = []
    for name in names:
        root = repository / name
        assert root.is_dir(), f"the wheel ships {name}, which is not in the tree"
        sources.extend(root.rglob("*.py"))
    assert sources, "no Python files found to check"

    offenders: list[str] = []
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"), str(source))
        # mutmut places deliberately broken copies beside each original body.
        # The source contract applies to the original; numbered generated copies
        # must not make the otherwise clean statistics baseline fail.
        for node in _shipped_calls(tree):
            target = node.func
            if not (
                isinstance(target, ast.Attribute)
                and target.attr in {"run", "Popen", "call", "check_output", "check_call"}
            ):
                continue
            if not (isinstance(target.value, ast.Name) and target.value.id == "subprocess"):
                continue
            keywords = {k.arg for k in node.keywords}
            wants_text = "text" in keywords or "universal_newlines" in keywords
            if wants_text and "encoding" not in keywords:
                offenders.append(f"{source.relative_to(repository)}:{node.lineno}")

    assert not offenders, (
        "these subprocess calls decode with the platform codec, which on Windows returns "
        "rc=0 with stdout=None instead of raising: " + ", ".join(offenders)
    )


# ----------------------------------------------------------------------------------------------
# Adding a project to a stack somebody else provisioned
# ----------------------------------------------------------------------------------------------


def _stack(tmp_path: Path, *, db_volume: str, tenants: dict[str, str]) -> Path:
    """A compose file with a chosen db mount and chosen tenant images."""
    document = {
        "name": "recall-test",
        "services": {
            "db": {"image": "pgvector/pgvector:pg16", "volumes": [f"{db_volume}:/var/lib/postgresql/data"]},
            **{
                f"recall-{tenant}": {"image": image, "environment": {"RECALL_TENANT": tenant}}
                for tenant, image in tenants.items()
            },
        },
        "volumes": {"pgdata": None},
    }
    path = tmp_path / "docker-compose.recall.yml"
    write_compose(path, document)
    return path


def test_a_new_project_inherits_the_image_its_siblings_already_run(tmp_path: Path) -> None:
    """⚠️ Defaulting to THIS version's tag gives one project a different recall from the rest.

    `_default_image` is scoped to `recall.__version__`, so a stack provisioned by an older install
    carries an older tag. Adding a project after an upgrade would tag that one service with the new
    version while every existing corpus kept the old one — and Compose REUSES a tag rather than
    rebuilding it, so both start and neither complains. One project answering from a different
    recall than its siblings, with nothing on screen to say so.
    """
    compose = _stack(
        tmp_path, db_volume="pgdata", tenants={"default-docs": "recall-wizard:0.9.1"}
    )

    added = add_tenant_services(compose, {"myproject-docs": {"RECALL_TENANT": "myproject-docs"}})

    assert added == ("myproject-docs",)
    services = json.loads(compose.read_text(encoding="utf-8"))["services"]
    assert services["recall-myproject-docs"]["image"] == "recall-wizard:0.9.1", (
        "the new service must run what the stack already runs, not what this build happens to be"
    )


def test_a_stack_with_no_tenants_yet_takes_the_current_image(tmp_path: Path) -> None:
    """Nothing to inherit from, so the caller's default is the only answer available."""
    compose = _stack(tmp_path, db_volume="pgdata", tenants={})

    add_tenant_services(
        compose, {"first-docs": {"RECALL_TENANT": "first-docs"}}, image="recall-wizard:9.9.9"
    )

    services = json.loads(compose.read_text(encoding="utf-8"))["services"]
    assert services["recall-first-docs"]["image"] == "recall-wizard:9.9.9"


def test_disagreeing_images_are_left_alone_rather_than_reconciled(tmp_path: Path) -> None:
    """A hand-edited stack is not this function's to normalise.

    Inheriting from an ambiguous set would mean picking one of a user's deliberate choices at
    random. Falling back to the caller's default is at least a stated rule.
    """
    compose = _stack(
        tmp_path,
        db_volume="pgdata",
        tenants={"a-docs": "recall-wizard:0.9.1", "b-docs": "recall-wizard:0.9.2"},
    )

    add_tenant_services(
        compose, {"c-docs": {"RECALL_TENANT": "c-docs"}}, image="recall-wizard:9.9.9"
    )

    services = json.loads(compose.read_text(encoding="utf-8"))["services"]
    assert services["recall-c-docs"]["image"] == "recall-wizard:9.9.9"


def test_a_bind_mounted_database_is_refused_rather_than_extended(tmp_path: Path) -> None:
    """⛔ The bind mount is the layout that loses PostgreSQL WAL writes on Windows.

    That is why `DB_VOLUME` exists, and an intermittent WAL write failure is a corruption risk
    rather than an availability one. A stack provisioned before that change still has the old mount;
    adding a project would put another corpus onto it. Refusing keeps the exposure from growing,
    and says what to do instead.

    Refusing rather than migrating is deliberate: moving the volume means moving a live database the
    user may be serving from, which is not something "add a project" should attempt unasked.
    """
    compose = _stack(
        tmp_path, db_volume="./pgdata", tenants={"default-docs": "recall-wizard:1.0.0"}
    )

    with pytest.raises(ValueError) as caught:
        add_tenant_services(compose, {"myproject-docs": {"RECALL_TENANT": "myproject-docs"}})

    message = str(caught.value)
    assert "./pgdata" in message, "the offending path must be named"
    assert "re-provision" in message, "a refusal without a remedy is only half the report"

    services = json.loads(compose.read_text(encoding="utf-8"))["services"]
    assert "recall-myproject-docs" not in services, "and nothing may be written"


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(
            "C:/Users/alice/recall/database:/var/lib/postgresql/data", id="windows-as-posix"
        ),
        pytest.param("C:\\Users\\alice\\database:/var/lib/postgresql/data", id="windows-backslash"),
        pytest.param("D:/data:/var/lib/postgresql/data:rw", id="windows-with-access-mode"),
        pytest.param("/home/u/recall/database:/var/lib/postgresql/data", id="posix-absolute"),
        pytest.param("./pgdata:/var/lib/postgresql/data", id="relative"),
        pytest.param("~/recall/db:/var/lib/postgresql/data", id="home-relative"),
        pytest.param(
            {"type": "bind", "source": "C:/data", "target": "/var/lib/postgresql/data"},
            id="long-syntax-bind",
        ),
    ],
)
def test_every_host_path_shape_is_refused(tmp_path: Path, entry: object) -> None:
    """⛔ **The Windows cases are why this is parametrised, and they were the ones that got through.**

    The first version split each entry on its FIRST colon, so
    `C:/Users/alice/recall/database:/var/lib/postgresql/data` yielded the source `"C"` — no
    separator, no leading dot — and was waved through as a named volume. Five auditors found it
    independently and three executed it. Released v0.9.6 wrote exactly that string,
    `f"{database_dir.as_posix()}:{DB_MOUNT}"` off an absolute `data_root`, so the guard was inert
    for every real Windows install, on the one platform whose intermittent WAL corruption is the
    entire reason it exists.

    The original test used `./pgdata`, which is refused by any implementation, so the suite agreed
    with the bug.

    ⚠️ The second attempt was ALSO wrong on the same input: parsing right-to-left strips the target,
    then strips again because `/Users/...` starts with a slash too, arriving back at `"C"`. Hence
    the explicit drive-prefix check, and hence this case being pinned by id.
    """
    compose = _stack(tmp_path, db_volume="pgdata", tenants={"default-docs": "recall-wizard:1.0.0"})
    document = json.loads(compose.read_text(encoding="utf-8"))
    document["services"]["db"]["volumes"] = [entry]
    write_compose(compose, document)

    with pytest.raises(ValueError, match="rather than in a Docker volume|could not be determined"):
        add_tenant_services(compose, {"myproject-docs": {"RECALL_TENANT": "myproject-docs"}})

    services = json.loads(compose.read_text(encoding="utf-8"))["services"]
    assert "recall-myproject-docs" not in services, "nothing may be written on a refusal"


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("pgdata:/var/lib/postgresql/data", id="named"),
        pytest.param("pgdata:/var/lib/postgresql/data:rw", id="named-with-mode"),
        pytest.param("recall_pg-data.1:/var/lib/postgresql/data", id="named-with-punctuation"),
        pytest.param(
            {"type": "volume", "source": "pgdata", "target": "/var/lib/postgresql/data"},
            id="long-syntax-volume",
        ),
    ],
)
def test_a_named_volume_is_never_refused(tmp_path: Path, entry: object) -> None:
    """The other half: a guard that refuses everything is not a guard, it is an outage.

    The allowlist is positive — only a Docker named volume passes — so this is what stops the
    fail-closed direction from breaking every current install.
    """
    compose = _stack(tmp_path, db_volume="pgdata", tenants={"default-docs": "recall-wizard:1.0.0"})
    document = json.loads(compose.read_text(encoding="utf-8"))
    document["services"]["db"]["volumes"] = [entry]
    write_compose(compose, document)

    assert add_tenant_services(
        compose, {"myproject-docs": {"RECALL_TENANT": "myproject-docs"}}
    ) == ("myproject-docs",)


def test_a_named_volume_is_not_mistaken_for_a_host_path(tmp_path: Path) -> None:
    """The guard must not refuse the layout it exists to protect."""
    compose = _stack(
        tmp_path, db_volume="pgdata", tenants={"default-docs": "recall-wizard:1.0.0"}
    )

    added = add_tenant_services(compose, {"myproject-docs": {"RECALL_TENANT": "myproject-docs"}})

    assert added == ("myproject-docs",)


def test_the_dockerfile_follows_the_inherited_tag_not_the_running_version(tmp_path) -> None:
    """⛔ The tag decides what runs, so the Dockerfile beside it must name the same version.

    `add_tenant_services` inherits the existing stack's image tag so a new project runs the same
    recall as its siblings. `write_compose` then regenerated the Dockerfile at whatever version the
    WIZARD was, which put the two in disagreement.

    Measured before the fix, on a 0.9.1 stack under a 0.9.6 wizard:

        new service's image tag: recall-wizard:0.9.1
        Dockerfile installs    : recall-rag==0.9.6

    Compose reuses a tag it already holds rather than building, so the container starts the 0.9.1
    image while every file on disk claims 0.9.6. That is the same silent-wrong-image failure
    `_default_image`'s docstring records, reintroduced through the very inheritance meant to
    prevent it.
    """
    import json

    from recall.wizard.stack import (
        COMPOSE_NAME,
        DB_IMAGE,
        DOCKERFILE_NAME,
        add_tenant_services,
        tenant_service,
        write_compose,
    )

    old = "0.9.1"
    compose = tmp_path / COMPOSE_NAME
    write_compose(
        compose,
        {
            "services": {
                "db": {"image": DB_IMAGE, "volumes": ["recall-db:/var/lib/postgresql"]},
                "recall-docs": tenant_service(
                    {"RECALL_TENANT": "docs"}, image=f"recall-wizard:{old}"
                ),
            }
        },
    )

    assert add_tenant_services(compose, {"newproj": {"RECALL_TENANT": "newproj"}}) == ("newproj",)

    services = json.loads(compose.read_text(encoding="utf-8"))["services"]
    tag = services["recall-newproj"]["image"]
    build = services["recall-newproj"]["build"]
    dockerfile = (tmp_path / build.get("dockerfile", DOCKERFILE_NAME)).read_text(encoding="utf-8")

    assert tag == f"recall-wizard:{old}", "the new service must join its siblings' image"
    assert "recall-rag[" in dockerfile
    assert f"=={old}" in dockerfile, (
        f"the tag says {old} and the Dockerfile does not; Compose will serve the {old} image under "
        "a file claiming otherwise"
    )


def test_a_foreign_image_tag_leaves_the_dockerfile_at_the_running_version(tmp_path) -> None:
    """A tag this module did not write carries no version to pin to, and guessing one is worse.

    `_image_version` recognises only `recall-wizard:<version>`. Somebody running their own
    `myco/recall:latest` gets the running version in the Dockerfile — the previous behaviour, which
    is right when there is nothing better to infer, rather than a version parsed out of a string
    that was never a version.
    """
    import json

    from recall import __version__
    from recall.wizard.stack import (
        COMPOSE_NAME,
        DB_IMAGE,
        DOCKERFILE_NAME,
        add_tenant_services,
        tenant_service,
        write_compose,
    )

    compose = tmp_path / COMPOSE_NAME
    write_compose(
        compose,
        {
            "services": {
                "db": {"image": DB_IMAGE, "volumes": ["recall-db:/var/lib/postgresql"]},
                "recall-docs": tenant_service(
                    {"RECALL_TENANT": "docs"}, image="myco/recall:latest"
                ),
            }
        },
    )

    add_tenant_services(compose, {"newproj": {"RECALL_TENANT": "newproj"}})

    services = json.loads(compose.read_text(encoding="utf-8"))["services"]
    assert services["recall-newproj"]["image"] == "myco/recall:latest"
    assert f"=={__version__}" in (tmp_path / DOCKERFILE_NAME).read_text(encoding="utf-8")


def test_image_version_reads_back_only_tags_this_module_writes() -> None:
    """The parser is narrow on purpose: its output PINS what a Dockerfile installs."""
    from recall.wizard.stack import _image_version

    assert _image_version("recall-wizard:0.9.1") == "0.9.1"
    assert _image_version("recall-wizard:1.0.0rc1") == "1.0.0rc1"
    for foreign in (
        "myco/recall:latest",
        "recall-wizard",
        "recall-wizard:",
        "recall-desktop-recall:local",
        "ghcr.io/someone/recall-wizard:0.9.1",
    ):
        assert _image_version(foreign) is None, f"{foreign!r} must not yield a version to pin to"


def test_generated_stack_pins_host_fastembed_and_retains_the_inherited_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A matching RE-call version alone cannot identify the runtime that built the index."""
    from importlib import metadata

    from recall.wizard import stack

    installed = {"fastembed": "0.9.1", "onnxruntime": "1.31.1", "tokenizers": "0.23.3"}
    with monkeypatch.context() as patch:
        patch.setattr(metadata, "version", installed.__getitem__)
        image = stack._default_image()

    path = tmp_path / "docker-compose.recall.yml"
    write_compose(path, compose_document(_spec(tmp_path, recall_image=image)))
    service = json.loads(path.read_text(encoding="utf-8"))["services"]["recall-myapp-docs"]
    recipe = tmp_path / service["build"]["dockerfile"]
    command = next(line for line in recipe.read_text(encoding="utf-8").splitlines() if "pip install" in line)
    for name, version in installed.items():
        assert f'"{name}=={version}"' in command, f"{name} must match the host's runtime"

    with monkeypatch.context() as patch:
        patch.setattr(metadata, "version", {**installed, "onnxruntime": "1.32.0"}.__getitem__)
        newer_image = stack._default_image()
    assert newer_image != image, "Compose could reuse the older runtime under the same tag"

    add_tenant_services(path, {"other-docs": {"RECALL_TENANT": "other-docs"}}, image=newer_image)
    services = json.loads(path.read_text(encoding="utf-8"))["services"]
    assert services["recall-myapp-docs"] == service
    added = services["recall-other-docs"]
    assert added["image"] == image
    assert (tmp_path / added["build"]["dockerfile"]).read_bytes() == recipe.read_bytes()
    assert recipe.read_text(encoding="utf-8").count('"onnxruntime==1.31.1"') == 1


def test_the_dockerfile_extras_follow_the_pinned_version() -> None:
    """⛔ Making the Dockerfile follow the inherited tag made it UNBUILDABLE on old stacks.

    The image-tag fix taught `write_compose` to pin the version the stack actually runs, so a 0.9.1
    stack keeps serving 0.9.1. But `_IMAGE_EXTRAS` is a constant including `documents`, and that
    extra first shipped in 0.9.6 — so adding a project to an older stack wrote
    `recall-rag[mcp,fastembed,documents]==0.9.1`, and the post-install import assertion turned that
    into a hard build failure. One silent bug traded for a loud one, which is better, but still a
    stack the wizard writes and cannot build.

    The extras and the assertion now both follow the pinned version.
    """
    from recall.wizard.stack import dockerfile_text

    def _pin(version: str) -> str:
        """The `pip install` line only. The file's PROSE names `documents` while explaining why an
        old release lacks it, so asserting over the whole text matches the comment rather than the
        command — the same code-versus-prose trap this suite has hit before."""
        return next(
            line for line in dockerfile_text(version).splitlines() if "pip install" in line
        )

    for old in ("0.9.1", "0.9.5"):
        assert "documents" not in _pin(old), f"{old} predates the documents extra"
        assert "pdfplumber" not in dockerfile_text(old), "its packages must not be asserted either"
        assert "mcp,fastembed" in _pin(old), "the extras that DID exist must still be requested"

    for current in ("0.9.6", "0.9.7"):
        assert "documents" in _pin(current)
        assert "pdfplumber, docx, openpyxl, pptx, bs4" in dockerfile_text(current), (
            "from 0.9.6 the extra exists, so a silently-missing one must stay a build failure"
        )


def test_an_unparseable_version_keeps_the_current_extras() -> None:
    """A pre-release or local build carries current extras; guessing 'legacy' drops them silently.

    Of the two failure directions, dropping document extraction from an image that should have it
    is the quieter one, so it is the wrong default.
    """
    from recall.wizard.stack import dockerfile_text

    def _pin(version: str) -> str:
        return next(
            line for line in dockerfile_text(version).splitlines() if "pip install" in line
        )

    assert "documents" in _pin("1.0.0rc1")
    assert "documents" in _pin("someones-branch-build")


def test_every_generated_dockerfile_is_syntactically_valid() -> None:
    """⛔ **My fix for the extras bug emitted a Dockerfile Docker cannot parse.**

    Refactoring the post-install assertion into a conditional expression dropped the line
    continuation after `import fastembed`, so the RUN instruction terminated there and the next line
    began with `&&`. Docker fails with `unknown instruction: &&`. Every version at or above 0.9.6 —
    the default path, including the current release — generated an unbuildable file, which is
    strictly worse than the unbuildable PIN that refactor was fixing.

    Two auditors found it independently. The tests written alongside that fix asserted only that a
    fragment was PRESENT, and a continuation is a property of the line BEFORE it, so a substring
    check cannot express the invariant. This one can: inside a RUN block, every line except the last
    must end with a backslash.
    """
    from recall.wizard.stack import dockerfile_text

    verbs = {"FROM", "RUN", "WORKDIR", "COPY", "ENV", "ARG", "CMD", "ENTRYPOINT", "EXPOSE", "USER"}

    for version in ("0.9.1", "0.9.5", "0.9.6", "0.9.7", "1.0.0"):
        lines = dockerfile_text(version).splitlines()
        continuing = False
        for number, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continuing = False
                continue
            if not continuing:
                verb = stripped.split(" ", 1)[0]
                assert verb in verbs, (
                    f"{version}: line {number} starts a new instruction with {verb!r}, which is not "
                    f"a Dockerfile verb. The line before it is missing its continuation.\n{line}"
                )
            continuing = line.rstrip().endswith("\\")


def test_a_prerelease_never_claims_an_extra_its_release_introduced() -> None:
    """⛔ Digit extraction CONCATENATED, so `"5rc1"` became 51 and 0.9.5rc1 sorted above 0.9.6.

    That pinned `documents` on a release predating it — the unbuildable image `_publishes_documents`
    exists to prevent, reintroduced by the function meant to prevent it. A suffix also means
    PRE-release, which sorts below the release it precedes.
    """
    from recall.wizard.stack import _publishes_documents

    for older in (
        "0.9.5rc1", "0.9.2b3", "0.9.1rc1", "0.9.6rc1", "0.9.6.rc1",
        "0.9.6.dev1", "0.9.6.0a1", "0.9.6a.post1", "0.9.6b.dev1", "0.9.5", "0.9",
    ):
        assert not _publishes_documents(older), f"{older} predates the documents extra"

    for current in ("0.9.6", "0.9.7", "0.9.10", "0.10.0", "1.0", "v0.9.6"):
        assert _publishes_documents(current), f"{current} is at or after 0.9.6"

    # An unparseable version keeps the CURRENT extras: dropping extraction from an image that should
    # have it is the quieter failure, so it is the wrong default.
    assert _publishes_documents("someones-branch-build")


def test_recipe_failure_preserves_compose(tmp_path, monkeypatch) -> None:
    from recall.wizard import stack

    path = tmp_path / "compose.json"
    old = b'{"services": {}}'
    path.write_bytes(old)

    def refuse_recipe(*args, **kwargs):
        raise OSError("fixture recipe write failed")

    monkeypatch.setattr(stack, "write_dockerfile", refuse_recipe)
    with pytest.raises(OSError, match="fixture recipe write failed"):
        stack.write_compose(path, {"services": {"new": {}}})
    assert path.read_bytes() == old


def test_publication_failure_preserves_compose_and_recipe(tmp_path, monkeypatch) -> None:
    from recall import atomic_write
    from recall.wizard import stack

    path = tmp_path / "compose.json"
    recipe = tmp_path / stack.DOCKERFILE_NAME
    def document(version):
        return {"services": {
            "docs": stack.tenant_service({}, image=f"recall-wizard:{version}"),
            "build-only": {"build": {"dockerfile": "./Dockerfile"}},
            "short-form": {"build": "."},
        }}

    stack.write_compose(path, document("0.9.5"), dockerfile_version="0.9.5")
    old_compose = path.read_bytes()
    old_recipe = recipe.read_bytes()
    write = atomic_write.atomic_write_bytes

    def refuse_compose(target, payload, **kwargs):
        if target == path:
            builds = [service["build"] for service in json.loads(payload)["services"].values()]
            new_recipe = tmp_path / builds[0]["dockerfile"]
            assert all(tmp_path / build["dockerfile"] == new_recipe for build in builds)
            assert new_recipe != recipe
            assert "==0.9.6" in new_recipe.read_text(encoding="utf-8")
            assert recipe.read_bytes() == old_recipe
            raise OSError("fixture publication failed")
        return write(target, payload, **kwargs)

    monkeypatch.setattr(atomic_write, "atomic_write_bytes", refuse_compose)
    with pytest.raises(OSError, match="fixture publication failed"):
        stack.write_compose(path, document("0.9.6"), dockerfile_version="0.9.6")
    assert path.read_bytes() == old_compose
    assert recipe.read_bytes() == old_recipe


def test_lock_failure_preserves_compose(tmp_path, monkeypatch) -> None:
    from recall.wizard import config_lock, stack

    path = tmp_path / "compose.json"
    old = b'{"services": {}}'
    path.write_bytes(old)

    def refuse_lock(target):
        assert target == tmp_path / stack.COMPOSE_NAME
        raise OSError("fixture lock unavailable")

    monkeypatch.setattr(config_lock, "configuration_lock", refuse_lock)
    with pytest.raises(OSError, match="fixture lock unavailable"):
        stack.write_compose(path, {"services": {"new": {}}})
    assert path.read_bytes() == old
    assert not (tmp_path / stack.DOCKERFILE_NAME).exists()


def test_a_docker_tag_spelling_never_pins_an_extra_the_release_lacks() -> None:
    """⛔ **FIX-06.** Two shapes reached the wrong answer, in opposite directions.

    `v0.9.5` and `0.9.post1` both returned True and pinned the `documents` extra on a release that
    predates it, producing an image whose own import assertion cannot pass. `0.9.6+local` returned
    False and silently dropped document extraction, contradicting this function's own docstring.

    A leading `v` is an ordinary Docker tag spelling and reaches here through `_image_version`
    reading an existing compose file. PEP 440 puts local metadata ABOVE its base release, and
    `.post` is a post-release, not a pre-release; folding every suffix into "pre-release" was wrong
    in the direction that loses the extra.
    """
    from recall.wizard.stack import _publishes_documents

    expected = {
        # A `v` prefix must not change the answer in either direction.
        "v0.9.5": False,
        "v0.9.7": True,
        # Local metadata sorts ABOVE the base release.
        "0.9.6+local": True,
        "0.9.5+local": False,
        # A post-release sorts above its base; `0.9.post1` is still below 0.9.6.
        "0.9.post1": False,
        "0.9.6.post1": True,
        # Pre-releases stay below the release they precede.
        "0.9.6rc1": False,
        "0.9.6a1": False,
        "0.9.7rc1": True,
        # The plain cases, as a control that this is not just refusing everything.
        "0.9.5": False,
        "0.9.6": True,
        "0.9.10": True,
        "0.10.0": True,
        # Genuinely unparseable keeps the CURRENT extras, which is the documented default.
        "latest": True,
        "main": True,
        "": True,
    }
    wrong = {v: _publishes_documents(v) for v, e in expected.items() if _publishes_documents(v) != e}
    assert not wrong, f"wrong answers: {wrong} (expected {[expected[v] for v in wrong]})"
