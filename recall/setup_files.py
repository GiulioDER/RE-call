"""The files the setup wizard writes, and the calibration it builds from files.

The `.env` block, the CLAUDE.md and MEMORY.md scaffolds, the local path checks, and
`calibrate_from_files`. Moved verbatim from `recall.setup`, which re-exports every name; it never
imports that module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from recall._env import _unquote, refuse_removed_entailment
from recall.calibration import Calibration, from_samples, save
from recall.embeddings import resolve_embedder
from recall.application.calibration_files import CalibrationReport
from recall.calibration_sampling import load_labeled_queries
from recall.memory_index import DEFAULT_MEMORY_DIR

SETUP_BEGIN = "# recall setup begin"
SETUP_END = "# recall setup end"


DEFAULT_CALIBRATION_PATH = Path("calibration.json")


CLAUDE_MD_BEGIN = "<!-- recall setup begin -->"
CLAUDE_MD_END = "<!-- recall setup end -->"
DEFAULT_CLAUDE_MD_PATH = Path("CLAUDE.md")


@dataclass(frozen=True)
class CalibrationResult:
    path: Path
    calibration: Calibration
    report: CalibrationReport


def _removed_entailment_problem(path: Path) -> str | None:
    """Why a `.env` must not be rewritten, if it still turns the removed entailment judge on.

    A wizard before the removal wrote `RECALL_ENTAILMENT="1"` inside its managed block when the
    judge was chosen, and `_update_env_block` rebuilds that block from the current answers alone.
    A re-run would therefore drop the key without a word, and the refusal every other entry point
    gives (`recall._env.refuse_removed_entailment`) would never fire for that deployment again, so
    it would be served wider results with nothing to say so. The first occurrence of the key wins,
    as in `recall._env.load_dotenv`. Returns the refusal text, or None when the file is fine.
    """
    if not path.exists():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = raw.strip().partition("=")
        if sep and key.strip() == "RECALL_ENTAILMENT":
            try:
                refuse_removed_entailment({"RECALL_ENTAILMENT": _unquote(value)})
            except ValueError as exc:
                return f"{path}: {exc}"
            return None
    return None


def _refuse_removed_entailment_in(path: Path) -> None:
    """Exit with `_removed_entailment_problem`'s text when `path` must not be rewritten."""
    problem = _removed_entailment_problem(path)
    if problem is not None:
        raise SystemExit(problem)


def _update_env_block(path: Path, values: dict[str, str]) -> Path | None:
    from recall.wizard.client_config import _protect_project_env, _write_private_configuration

    # Every writer of the managed block refuses here (`recall setup` and `recall wizard` both
    # rebuild it), so neither can drop a leftover RECALL_ENTAILMENT; `run_setup_wizard` also
    # checks before its first question, so a refusal there costs no answers.
    _refuse_removed_entailment_in(path)
    ignore = _protect_project_env(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    start = next((i for i, line in enumerate(lines) if line.strip() == SETUP_BEGIN), None)
    end = next((i for i, line in enumerate(lines) if line.strip() == SETUP_END), None)
    block = [SETUP_BEGIN]
    for key, value in values.items():
        block.append(f"{key}={_quote_env(value)}")
    block.append(SETUP_END)
    if start is not None and end is not None and end >= start:
        lines = [*lines[:start], *block, *lines[end + 1 :]]
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(block)
    _write_private_configuration(path, "\n".join(lines).rstrip() + "\n")
    return ignore


def _update_markdown_block(path: Path, begin: str, end: str, content: str) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    start = next((i for i, line in enumerate(lines) if line.strip() == begin), None)
    stop = next((i for i, line in enumerate(lines) if line.strip() == end), None)
    block = [begin, *content.splitlines(), end]
    if start is not None and stop is not None and stop >= start:
        lines = [*lines[:start], *block, *lines[stop + 1 :]]
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(block)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _claude_md_block() -> str:
    return (
        "## Using recall\n"
        "\n"
        "This project is indexed by recall. Call `recall_search` before proposing an idea, "
        "forming a hypothesis, or repeating past work. If a closed decision or falsified "
        "hypothesis surfaces, do not re-litigate it.\n"
        "\n"
        "- When `abstained` is true, no hit survived the trust gate (or `decision: abstain` from "
        "`recall_evidence`): say you do not know instead of answering from degraded hits. One "
        "exception: for a question about a later date, a hit listed in `upcoming.candidates` may "
        "answer it when that date is inside the hit's own period.\n"
        "- For the upcoming exception above, use `recall_search` and cite the listed hit's "
        "`chunk_id`. For other answers from memory, use `recall_evidence` and cite only "
        "`chunk_id` values from its `items`.\n"
        "- Write new durable facts to `memory/`, one file per fact, indexed by "
        "`memory/MEMORY.md` (see that file for the format), then call `recall_index` on "
        "`memory/` so the new file and the updated index both become searchable.\n"
        "- Give every new memory file `valid_from: YYYY-MM-DD`, the day you learned the fact. "
        "Leave `valid_until` out unless you know a real end date: an absent value reads as "
        "unknown, a guessed one reads as judged, and the guess is worse.\n"
        "- When a fact stops being true, do not edit or delete the file that states it. Write a "
        "NEW file carrying `supersedes: <old-file>` and leave the old one in place. That is what "
        "lets recall serve the correction while still explaining a decision made under the old "
        "fact; overwriting destroys the only record that the old fact was ever believed.\n"
    )


def scaffold_claude_md(path: Path = DEFAULT_CLAUDE_MD_PATH) -> None:
    _update_markdown_block(path, CLAUDE_MD_BEGIN, CLAUDE_MD_END, _claude_md_block())


def _memory_md_starter(today: date | None = None) -> str:
    stamp = (today or date.today()).isoformat()
    return (
        "# Memory index\n"
        "\n"
        "This file is the project's memory index. Each fact below lives in its own file under "
        "`memory/`, with frontmatter:\n"
        "\n"
        "```markdown\n"
        "---\n"
        "name: <short-kebab-case-slug>\n"
        "description: <one-line summary, used to judge relevance>\n"
        f"valid_from: {stamp}\n"
        "metadata:\n"
        "  type: user | feedback | project | reference\n"
        "---\n"
        "\n"
        "<the fact>\n"
        "```\n"
        "\n"
        "`valid_from` is the day you learned the fact, in `YYYY-MM-DD`. A malformed date fails "
        "the index rather than passing silently.\n"
        "\n"
        "RE-call also reads `metadata.type` as a retrieval facet and recognizes optional "
        "`recall_graph` and `recall_record` metadata.\n"
        "\n"
        "`valid_until` is the day a fact stopped being true. Leave it out unless you know a real "
        "end date: an absent value reads as unknown, a guessed one reads as judged, and the "
        "guess is worse.\n"
        "\n"
        "When a fact stops being true, do not edit this file's entry or delete the memo. Write a "
        "NEW memo that closes the old one by naming it:\n"
        "\n"
        "```markdown\n"
        "---\n"
        "name: <slug-of-the-new-fact>\n"
        f"valid_from: {stamp}\n"
        "supersedes: <old-file>.md\n"
        "---\n"
        "```\n"
        "\n"
        "The old memo then stays retrievable with its successor named, which is what lets recall "
        "serve the correction and still explain a decision taken under the old fact. The target "
        "is matched on its name, so `old-file`, `old-file.md` and `[[old-file]]` all resolve to "
        "the same memo. The `Using recall` section of `CLAUDE.md` carries the same rule for the "
        "agent. `recall lint memory/` checks dates and edges without touching the database.\n"
        "\n"
        "Add one line per fact here as you create them:\n"
        "\n"
        "`- [Title](file.md) — one-line hook`\n"
    )


def scaffold_memory_index(
    memory_dir: Path = DEFAULT_MEMORY_DIR, today: date | None = None
) -> bool:
    memory_dir.mkdir(parents=True, exist_ok=True)
    index_path = memory_dir / "MEMORY.md"
    if index_path.exists():
        return False
    index_path.write_text(_memory_md_starter(today), encoding="utf-8")
    return True


def _quote_env(value: str) -> str:
    """Quote `value` for one `KEY=VALUE` line, and never let it span more than that one line.

    `\\n` and `\\r` are escaped to the two character sequences `\\\\n` and `\\\\r`, in addition to
    the existing backslash and quote escaping. Without this, a value carrying a raw newline broke
    out of its quoted line, and `recall/_env.py`'s line based parser read the continuation as an
    unrelated `KEY=VALUE` pair, letting a written value set a variable it never named.
    Other separators recognised by `splitlines()` are refused before any file is written.
    """
    if "\x00" in value:
        raise ValueError("Setup values cannot contain a NUL character")
    if any(ch in value for ch in "\v\f\x1c\x1d\x1e\x85\u2028\u2029"):
        raise ValueError("Setup values cannot contain an unsupported line separator")
    if value == "":
        return '""'
    if any(ch.isspace() or ch in "#\"'" for ch in value):
        escaped = (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
        )
        return '"' + escaped + '"'
    return value


def _resolve_output_path(raw: str | None, *, default: Path) -> Path:
    path = Path(raw).expanduser() if raw else default
    if path.exists() and path.is_dir():
        path = path / default.name
    return path.resolve()


def _looks_like_windows_path(raw: str) -> bool:
    return len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()


def _require_local_path(raw: str, *, label: str) -> Path:
    if _looks_like_windows_path(raw) and os.name != "nt":
        raise ValueError(
            f"{label} looks like a Windows host path ({raw!r}). Inside Docker, use the "
            "container path instead, for example /app/recall/eval/queries.json."
        )
    return Path(raw).expanduser().resolve()


def _require_local_output_path(raw: str | None, *, label: str, default: Path) -> Path:
    if raw and _looks_like_windows_path(raw) and os.name != "nt":
        raise ValueError(
            f"{label} looks like a Windows host path ({raw!r}). Inside Docker, use the "
            "container path instead, for example /app/recall/calibration.json."
        )
    return _resolve_output_path(raw, default=default)


def calibrate_from_files(
    *,
    dsn: str,
    embedder_name: str,
    queries_path: Path,
    corpus_dir: Path | None = None,
    out: Path | None = None,
    env: dict[str, str] | None = None,
) -> CalibrationResult:
    queries_path = _require_local_path(str(queries_path), label="Path to labeled queries JSON")
    corpus_dir = (
        _require_local_path(str(corpus_dir), label="Path to your corpus") if corpus_dir else None
    )
    out = _require_local_output_path(
        str(out) if out else None,
        label="Calibration output path",
        default=DEFAULT_CALIBRATION_PATH,
    )
    labeled = load_labeled_queries(queries_path)
    if not any(q["answerable"] for q in labeled) or not any(not q["answerable"] for q in labeled):
        raise ValueError(
            "queries file needs at least one answerable AND one unanswerable entry"
        )
    embedder = resolve_embedder(embedder_name, env=env)
    from recall.application.calibration_files import calibrate as run_calibration

    measured = run_calibration(
        dsn,
        embedder,
        corpus_dir=corpus_dir,
        labeled_queries=labeled,
    )
    cal = from_samples(
        embedder.name,
        measured.answerable_max_cos,
        measured.unanswerable_max_cos,
    )
    path = save(cal, out)
    return CalibrationResult(path=path, calibration=cal, report=measured)
