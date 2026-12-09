"""The whole `recall setup` interview, replayed against a recorded transcript.

Each scenario drives `run_setup_wizard` with scripted answers and stubs at every edge it touches:
the hardware probe, schema preparation, the reasoning probe, client detection, seeding,
scaffolding, registration and the skill copy. Nothing reaches a network, Docker, a database or a
paid API, and every file lands under the test's own directory. What is recorded, in order, is
every line printed (prompts included), every answer read and every stubbed call with its
arguments; then the exact `.env`, the files left behind, the returned values and any exception.

`tests/fixtures/setup_wizard_transcripts.json` holds the transcripts recorded from the wizard as
one function, before it was split into its steps. A difference in any of them is a change in what
a person running setup sees or gets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import recall.setup as recall_setup
from recall import setup_choices
from recall.seed import SeedPlan
from recall.setup import HardwareProbe, run_setup_wizard

GOLDEN = Path(__file__).parent / "fixtures" / "setup_wizard_transcripts.json"
DSN = "postgresql://example/recall"

ROOMY = HardwareProbe(
    cpu_count=8,
    gpu=None,
    free_bytes=100 * 1024**3,
    internet=True,
    fastembed_available=True,
    sentence_transformers_available=True,
    total_ram_bytes=16 * 1024**3,
)
SMALL = HardwareProbe(
    cpu_count=4,
    gpu="nvidia",
    free_bytes=100 * 1024**3,
    internet=True,
    fastembed_available=True,
    sentence_transformers_available=False,
    total_ram_bytes=4 * 1024**3,
)


class Cancelled(Exception):
    """Stands in for Ctrl+C at a prompt, without interrupting the test runner itself."""


@dataclass(frozen=True)
class Scenario:
    answers: tuple[str, ...]
    probe: HardwareProbe = ROOMY
    claude: bool = False
    codex: bool = False
    seed_files: int = 0
    skills: bool = False
    mcp_installed: bool = True
    registration: str = "registered"
    failing: frozenset[str] = frozenset()
    installed_skills: tuple[str, ...] = ("re-call",)
    existing_env: str | None = None
    exported_profile: str | None = None


SCENARIOS: dict[str, Scenario] = {
    # Enter at every yes or no question, so each default is what decides: security on, reasoning
    # off, scaffold on, seed on, both clients wired with both hooks, skill copy off.
    "fresh_install_defaults": Scenario(
        answers=("", "2", "1", "", "", "", "", "", "", "", ""),
        claude=True,
        codex=True,
        seed_files=2,
        skills=True,
    ),
    # Security off: three keys asked, one left blank; an out of range and a non-numeric pick
    # before the voyage embedder; the bge reranker, whose value carries extra keys; the
    # reasoning arm on OpenRouter, reusing the key given above; nothing to seed, no clients.
    "cloud_keys_invalid_pick_and_cloud_reasoning": Scenario(
        answers=(
            "n", "voyage-key", "", "openrouter-key",
            "99", "x", "6",
            "3",
            "y", "2", "1",
            "n",
        ),
    ),
    # An existing .env with lines of its own and an earlier managed block; a machine that cannot
    # run the heaviest embedder or any reranker; a local reasoning endpoint; Claude Code wired with
    # only the prompt-time hook, registration refused; Codex wired with the scaffold declined, so
    # no memory root; skills copied, one of two installed.
    "existing_env_unavailable_picks_and_refused_registration": Scenario(
        answers=(
            "maybe", "y",
            "4", "2",
            "2",
            "y", "", "qwen2.5",
            "no",
            "n",
            "y", "n", "yes",
            "Y",
            "y",
        ),
        probe=SMALL,
        claude=True,
        codex=True,
        seed_files=1,
        skills=True,
        registration="skipped",
        installed_skills=("re-call",),
        existing_env=(
            "USER_LINE=kept\n"
            "\n"
            "# recall setup begin\n"
            "RECALL_DSN=postgresql://old/recall\n"
            "RECALL_EMBEDDER=hashing\n"
            "# recall setup end\n"
            "AFTER_BLOCK=kept\n"
        ),
    ),
    # Both clients asked for, the mcp extra missing: neither is wired; the plugin guidance is
    # printed without skills; a profile is exported and the ms marco reranker chosen, so the
    # warning would show only if wiring had survived the gate.
    "wiring_requested_without_the_mcp_extra": Scenario(
        answers=("y", "2", "2", "n", "n", "y", "y", "y", "y"),
        claude=True,
        codex=True,
        mcp_installed=False,
        exported_profile="fast",
    ),
    # Every deferred step raises; each failure is reported and the next step still runs. The
    # exported profile meets the ms marco reranker the wiring will register.
    "every_deferred_step_fails_open": Scenario(
        answers=("y", "2", "2", "n", "y", "y", "y", "y", "y", "y", "y"),
        claude=True,
        codex=True,
        seed_files=1,
        skills=True,
        failing=frozenset(
            {"scaffold_claude_md", "seed_corpus", "register_mcp_server",
             "install_codex_integration", "install_user_skills"}
        ),
        exported_profile="fast",
    ),
    # No internet: hashing is the only embedder, said rather than offered as a menu of one, and
    # the reranker that cannot download its model is listed but not taken.
    "offline_machine_gets_hashing_without_a_menu": Scenario(
        answers=("y", "2", "n", "n"),
        probe=HardwareProbe(
            cpu_count=None,
            gpu=None,
            free_bytes=100 * 1024**3,
            internet=False,
            fastembed_available=True,
            sentence_transformers_available=True,
        ),
    ),
    # Interrupted at the scaffold question: nothing is written and no deferred step runs.
    "cancelled_mid_interview": Scenario(
        answers=("y", "2", "1", "n"),
        seed_files=1,
    ),
    # A .env that still sets a removed key is refused before the first question.
    "removed_entailment_refused_before_any_question": Scenario(
        answers=(),
        existing_env="# recall setup begin\nRECALL_ENTAILMENT=1\n# recall setup end\n",
    ),
}


def _plain(value: Any, root: Path) -> Any:
    """A JSON form of a stub's argument, with the test directory replaced by `<tmp>`."""
    if isinstance(value, Path):
        text = str(value)
        base = str(root)
        return "<tmp>" + text[len(base):].replace("\\", "/") if text.startswith(base) else text
    if isinstance(value, SeedPlan):
        return f"SeedPlan({_plain(value.root, root)}, {len(value.files)} files)"
    if isinstance(value, dict):
        return {str(k): _plain(v, root) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_plain(v, root) for v in value]
    if isinstance(value, recall_setup.Choice):
        return f"Choice({value.value})"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return type(value).__name__


def record(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    scenario = SCENARIOS[name]
    tmp_path = tmp_path.resolve()
    events: list[list[Any]] = []
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.delenv("RECALL_RETRIEVAL_PROFILE", raising=False)
    if scenario.exported_profile is not None:
        monkeypatch.setenv("RECALL_RETRIEVAL_PROFILE", scenario.exported_profile)
    env_path = root / ".env"
    if scenario.existing_env is not None:
        env_path.write_text(scenario.existing_env, encoding="utf-8")

    def stub(attr: str, result: Any = None, module: Any = recall_setup) -> None:
        def call(*args: Any, **kwargs: Any) -> Any:
            kwargs.pop("print_fn", None)
            events.append(["call", attr, _plain(list(args), tmp_path), _plain(kwargs, tmp_path)])
            if attr in scenario.failing:
                raise RuntimeError(f"{attr} failed at {DSN}")
            return result(*args, **kwargs) if callable(result) else result

        monkeypatch.setattr(module, attr, call)

    skill_sources = {"re-call": root / "plugin" / "skills" / "re-call",
                     "forget": root / "plugin" / "skills" / "forget"} if scenario.skills else {}
    files = tuple(root / f"note{i}.md" for i in range(scenario.seed_files))
    stub("probe_hardware", scenario.probe)
    stub("module_available", lambda name: scenario.mcp_installed or name != "mcp", setup_choices)
    stub("_prepare_schema_for_embedder")
    stub("probe_reasoning_model")
    stub("claude_code_detected", scenario.claude)
    stub("codex_code_detected", scenario.codex)
    stub("plan_seed", SeedPlan(root=root, files=files, total_bytes=100 * len(files)))
    stub("plugin_skill_sources", skill_sources)
    stub("user_skill_dir", tmp_path / "home" / ".claude" / "skills")
    stub("install_user_skills", list(scenario.installed_skills))
    stub("scaffold_claude_md")
    stub("scaffold_memory_index", True)
    stub("index_memory_directory")
    stub("seed_corpus", len(files))
    stub("register_mcp_server", scenario.registration)
    stub("install_hooks")
    stub("install_codex_integration")

    answers = iter(scenario.answers)

    def input_fn(_prompt: str = "") -> str:
        try:
            answer = next(answers)
        except StopIteration:
            raise Cancelled("interrupted at this prompt") from None
        events.append(["answer", answer])
        return answer

    def print_fn(*args: Any, **kwargs: Any) -> None:
        text = " ".join(str(a) for a in args).replace(str(tmp_path), "<tmp>")
        events.append(["print", text.replace("\\", "/"), kwargs.get("end", "\n")])

    returned: dict[str, str] | None = None
    raised: list[str] | None = None
    try:
        returned = run_setup_wizard(dsn=DSN, env_path=env_path, input_fn=input_fn,
                                    print_fn=print_fn)
    except (Cancelled, SystemExit) as exc:
        raised = [type(exc).__name__, str(exc).replace(str(tmp_path), "<tmp>").replace("\\", "/")]
    return {
        "events": events,
        "env": env_path.read_text(encoding="utf-8") if env_path.exists() else None,
        "files": sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")),
        "returned": returned,
        "raised": raised,
    }


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_the_interview_matches_its_recorded_transcript(name, golden, tmp_path, monkeypatch):
    """Prompts in order, every line printed, every call made, the .env written, the value returned.

    red_proofs.toml#setup-wizard-cloud-keys-not-written,
    red_proofs.toml#setup-wizard-mcp-gate-keeps-codex,
    red_proofs.toml#setup-wizard-memory-root-ignores-scaffold-answer,
    red_proofs.toml#setup-wizard-prompt-time-default-flipped,
    red_proofs.toml#setup-wizard-rerank-model-keys-dropped,
    red_proofs.toml#setup-wizard-seed-asked-before-scaffold
    """
    actual = record(name, tmp_path, monkeypatch)
    expected = golden[name]
    assert actual["events"] == expected["events"]
    assert actual["env"] == expected["env"]
    assert actual["files"] == expected["files"]
    assert actual["returned"] == expected["returned"]
    assert actual["raised"] == expected["raised"]


def test_every_scenario_has_a_recorded_transcript(golden):
    assert sorted(golden) == sorted(SCENARIOS)
