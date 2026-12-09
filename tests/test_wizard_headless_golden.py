"""The headless run, end to end, against stubbed services: what it prints, its exit code, what it touches.

Each scenario drives `run_headless` the way `recall wizard --headless` does, with every service that
would reach Docker, the network or a database replaced by a recorder, and compares three things
against `tests/fixtures/wizard_headless_golden.json`: the progress lines and report text the
operator reads, the exit code the CLI derives from them (`_cmd_wizard`: a `PipelineRefusal` is a
message and exit 1, otherwise `0 if report.ok else 1`), and the ordered list of side effects. The
golden was recorded from the code before `run_headless` was split into phases, so the split is held
to the same output, branch by branch.
"""

from __future__ import annotations

import errno
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import recall.wizard.headless as headless
from recall.wizard.pipeline import CorpusOutcome, PipelineRefusal
from recall.wizard.wiring import SmokeResult

GOLDEN = Path(__file__).parent / "fixtures" / "wizard_headless_golden.json"


class _Recorder:
    """Stands in for `_RealServices`, appending every call to the shared event list."""

    def __init__(self, events: list[str], **behaviour: Any) -> None:
        self.events = events
        self.refuse: set[str] = behaviour.get("refuse", set())
        self.crash: set[str] = behaviour.get("crash", set())
        self.smoke_raises: set[str] = behaviour.get("smoke_raises", set())
        self.degrade: bool = behaviour.get("degrade", False)
        self.dim_raises: bool = behaviour.get("dim_raises", False)
        self.embedding_env_raises: bool = behaviour.get("embedding_env_raises", False)
        #: The database no longer holds what a previous run recorded.
        self.stale: bool = behaviour.get("stale", False)

    def dim(self) -> int:
        self.events.append("services.dim")
        if self.dim_raises:
            raise RuntimeError("no module named fastembed")
        return 64

    def apply_schema(self, dsn: str, *, dim: int) -> None:
        self.events.append(f"services.apply_schema {dsn} dim={dim}")

    def grant(self, dsn: str, *, role: str) -> None:
        self.events.append(f"services.grant {role}")

    def configure_fact_boundary(self, dsn: str, *, serving_role: str | None, controller_dsn: str) -> None:
        self.events.append(f"services.configure_fact_boundary {serving_role}")

    def server_embedding_env(self) -> dict[str, str]:
        self.events.append("services.server_embedding_env")
        if self.embedding_env_raises:
            raise ValueError("profile names a model path this host lacks")
        return {}

    def active_generation(self, tenant: str) -> str | None:
        self.events.append(f"services.active_generation {tenant}")
        return None if self.stale else f"gen_{tenant}"

    def has_legacy_rows(self, tenant: str) -> bool:
        self.events.append(f"services.has_legacy_rows {tenant}")
        return not self.stale

    def run(self, spec: Any, *, progress: Any = None) -> CorpusOutcome:
        self.events.append(f"services.run {spec.tenant}")
        if progress is not None:
            progress("build")
        if spec.tenant in self.refuse:
            raise PipelineRefusal(f"corpus {spec.tenant!r} refused for the test")
        if spec.tenant in self.crash:
            raise RuntimeError(f"psycopg: server closed the connection while building {spec.tenant}")
        if self.degrade:
            return CorpusOutcome(
                tenant=spec.tenant,
                generation_id=f"gen_{spec.tenant}",
                calibration_id=f"cal_{spec.tenant}",
                certified=False,
                promoted=False,
                degraded_reason="separability below the bar",
            )
        return CorpusOutcome(
            tenant=spec.tenant,
            generation_id=f"gen_{spec.tenant}",
            calibration_id=f"cal_{spec.tenant}",
            certified=True,
            promoted=True,
        )

    def index_legacy(self, spec: Any) -> headless.LegacyIndex:
        self.events.append(f"services.index_legacy {spec.tenant}")
        if spec.tenant in self.refuse:
            raise PipelineRefusal(f"corpus {spec.tenant!r} refused for the test")
        if spec.tenant in self.crash:
            raise RuntimeError(f"psycopg: connection lost while indexing {spec.tenant}")
        return headless.LegacyIndex(tenant=spec.tenant, files=3, chunks=11)

    def smoke(self, block: Any) -> SmokeResult:
        self.events.append(f"services.smoke {block.tenant}")
        if block.tenant in self.smoke_raises:
            raise RuntimeError("NoActiveGeneration: tenant has no active generation")
        return SmokeResult(
            tenant=block.tenant,
            query="a phrase from the corpus",
            hits=3,
            abstained=False,
            trust_state="trusted",
            failure_code=None,
        )


def _recording(events: list[str], name: str, real: Callable[..., Any], *, fail: bool = False) -> Callable[..., Any]:
    """`real`, preceded by an event naming it; or an OSError in its place when `fail`."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        events.append(name)
        if fail:
            raise OSError(errno.EACCES, "Permission denied", f"{name}.target")
        return real(*args, **kwargs)

    return wrapper


def _payload(tmp: Path, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dsn": "postgresql://recall:recall@127.0.0.1:1/recall",
        "migration_dsn": "postgresql://recall:recall@127.0.0.1:1/recall",
        "embedder": "hashing",
        "corpus_version": "2026-08-18",
        "docs_root": str(tmp / "docs"),
        "code_root": str(tmp / "repo"),
        "memory_root": str(tmp / "memory"),
        "project_root": str(tmp / "project"),
    }
    payload.update(overrides)
    return {key: value for key, value in payload.items() if value is not None}


def _stack(tmp: Path) -> dict[str, Any]:
    """The provisioning shape: `data_root` and no DSN, so the wizard starts the database."""
    return {"data_root": str(tmp / "store"), "dsn": None, "migration_dsn": None}


#: name -> (config overrides, recorder behaviour, which wrapped function fails, extra environment)
SCENARIOS: dict[str, tuple[Callable[[Path], dict[str, Any]], dict[str, Any], str, dict[str, str]]] = {
    "stack_success": (_stack, {}, "", {}),
    "dsn_success": (lambda tmp: {}, {}, "", {}),
    "dsn_stale": (lambda tmp: {}, {"stale": True}, "", {}),
    "no_project_root": (lambda tmp: {"project_root": None}, {}, "", {}),
    "corpus_refused_and_failed": (lambda tmp: {}, {"refuse": {"default-docs"}, "crash": {"default-code"}}, "", {}),
    "memory_refused": (lambda tmp: {}, {"refuse": {"default-memory"}}, "", {}),
    "memory_failed": (lambda tmp: {}, {"crash": {"default-memory"}}, "", {}),
    "degraded_first_install": (lambda tmp: {}, {"degrade": True}, "", {}),
    "smoke_raises": (lambda tmp: {}, {"smoke_raises": {"default-docs"}}, "", {}),
    "desktop_profile_fails": (_stack, {}, "write_runtime_profile", {}),
    "project_files_fail": (lambda tmp: {}, {}, "write_project_files", {}),
    "registration_fails": (lambda tmp: {}, {}, "register_local_scope", {}),
    "refused_plan": (lambda tmp: {}, {}, "default_plan", {}),
    "refused_mcp_missing": (lambda tmp: {}, {}, "find_spec_mcp", {}),
    "refused_embedder": (lambda tmp: {}, {"dim_raises": True}, "", {}),
    "refused_profile_with_stack": (_stack, {}, "", {"RECALL_EMBED_PROFILE": "local-profile"}),
    "refused_database_start": (_stack, {}, "bring_up", {}),
    "refused_two_databases": (
        lambda tmp: {"migration_dsn": "postgresql://recall:recall@127.0.0.1:1/other"}, {}, "", {}
    ),
    "refused_embedding_env": (lambda tmp: {}, {"embedding_env_raises": True}, "", {}),
    "refused_atomic_mode": (lambda tmp: {}, {}, "", {"RECALL_ATOMIC_RESCUE_MODE": "sometimes"}),
}


def _normalise(text: str, tmp: Path) -> str:
    for root in (str(tmp), tmp.as_posix()):
        text = text.replace(root, "<tmp>")
    return text.replace("\\", "/")


def run_scenario(name: str, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Drive one scenario and return what the golden holds for it, paths made relative to `tmp`."""
    overrides, behaviour, failing, environment = SCENARIOS[name]
    for variable in (
        "RECALL_EMBED_PROFILE",
        "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT",
        "RECALL_ATOMIC_RESCUE_WHEN_MISSING",
        "RECALL_EMBED_CACHE_MAX_MB",
        "PGPORT",
    ):
        monkeypatch.delenv(variable, raising=False)
    # Off, so the run does not depend on whether this Python has the `atomic` extra.
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    # The server blocks carry the cache settings of the shell that ran the install, and the suite's
    # conftest switches the cache off; pinned so the report reads the same inside and outside it.
    monkeypatch.setenv("RECALL_EMBED_CACHE", "0")
    for variable, value in environment.items():
        monkeypatch.setenv(variable, value)

    events: list[str] = []
    real_find_spec = headless.importlib.util.find_spec
    monkeypatch.setattr(
        headless.importlib.util,
        "find_spec",
        lambda module, *a: (None if failing == "find_spec_mcp" else object())
        if module == "mcp"
        else real_find_spec(module, *a),
    )
    if failing == "default_plan":
        monkeypatch.setattr(
            headless, "default_plan", lambda **kw: (_ for _ in ()).throw(ValueError("docs_root is code_root"))
        )
    monkeypatch.setattr(headless, "source_install_note", lambda: None)
    monkeypatch.setattr(headless, "existing_port", lambda path: None)
    monkeypatch.setattr(headless, "choose_port", lambda: 5455)

    def bring_up(path: Path, *, project_name: str, services: tuple[str, ...] = ()) -> None:
        events.append(f"bring_up {services}")
        if failing == "bring_up":
            raise RuntimeError("docker: daemon not running")

    monkeypatch.setattr(headless, "bring_up", bring_up)
    monkeypatch.setattr(headless, "wait_for_database", lambda dsn: events.append(f"wait_for_database {dsn}"))
    monkeypatch.setattr(
        headless,
        "install_client_extras",
        lambda blocks, **kw: events.append(f"install_client_extras {[b.tenant for b in blocks]}")
        or (("claude", "hooks installed"),),
    )
    for wrapped in ("write_compose", "write_runtime_profile", "register_local_scope", "write_project_files", "save_state"):
        monkeypatch.setattr(
            headless, wrapped, _recording(events, wrapped, getattr(headless, wrapped), fail=failing == wrapped)
        )

    payload = _payload(tmp, **overrides(tmp))
    (tmp / "project").mkdir(exist_ok=True)
    claude_config = tmp / "claude.json"
    if not claude_config.exists():
        claude_config.write_text("{}", encoding="utf-8")
    config_path = tmp / "wizard.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    config = headless.load_config(config_path)

    progress: list[str] = []
    try:
        report = headless.run_headless(
            config,
            services=_Recorder(events, **behaviour),
            progress=progress.append,
            state_path=tmp / "wizard.state.json",
            profile_path=tmp / "runtime.json",
            claude_config_path=claude_config,
        )
    except PipelineRefusal as exc:
        exit_code, output = 1, str(exc)
    else:
        exit_code, output = (0 if report.ok else 1), report.render()
    return {
        "exit_code": exit_code,
        "progress": [_normalise(line, tmp) for line in progress],
        "output": _normalise(output, tmp).splitlines(),
        "events": [_normalise(event, tmp) for event in events],
    }


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_the_headless_run_matches_its_golden(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report text, exit code and ordered side effects, per branch of the run.

    red_proofs.toml#wizard-headless-builds-after-indexing and
    red_proofs.toml#wizard-headless-skips-the-mcp-refusal
    """
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))[name]

    assert run_scenario(name, tmp_path, monkeypatch) == expected


@pytest.mark.parametrize(("second", "golden"), [("dsn_success", "resumed"), ("dsn_stale", "resumed_stale")])
def test_a_second_run_resumes_from_the_first_ones_state(
    second: str, golden: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse, and the rebuild of a record the database no longer holds, need an earlier run's state.

    red_proofs.toml#wizard-headless-builds-after-indexing
    """
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))[golden]

    run_scenario("dsn_success", tmp_path, monkeypatch)

    assert run_scenario(second, tmp_path, monkeypatch) == expected

