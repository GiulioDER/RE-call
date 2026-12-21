"""Command parsing and repository scope for the general knowledge hook: the programs a shell
command runs, and which repository the hook is running in.

Split out of `recall_hooks.general_knowledge` as a pure move; that module re-exports every name,
and this one does not import it. Standard library only, like the rest of the hook.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .knowledge_records import Entry

#: The most command text the matcher analyses, so its cost is bounded by this cap and not by the
#: input. A command can carry a heredoc body of hundreds of kilobytes, and parsing it costs time on
#: every `Bash` call (0.39 s for 100 KB of separators) for a program that is named in the first
#: lines. Program extraction and `command_regex` triggers both see only the first
#: `MAX_COMMAND_CHARS` characters.
MAX_COMMAND_CHARS = 16384

#: Words that precede the real program and are skipped (case-insensitive). Their flags are NOT
#: understood: `sudo -u root pytest` yields the program `-u`. That is deliberate, a rule that
#: guessed which flags take an argument would be wrong in the other direction.
_WRAPPERS = frozenset({"sudo", "env", "time", "nohup"})
#: A leading `NAME=value` token (also `$env:NAME=value`): never a program, so it is skipped.
_ASSIGNMENT = re.compile(r"^[^=/\\]+=")
_PATH_SEPARATOR = re.compile(r"[\\/]")
_EXE_SUFFIX = re.compile(r"\.exe$", re.IGNORECASE)
#: Programs whose arguments name a remote host.
_HOST_PROGRAMS = frozenset({"ssh", "scp", "sftp", "rsync"})

#: One pass over a command. Alternation order matters: `&&` and `||` before the single `&` and `|`,
#: so they are one separator each. A word is a run of atoms: a double or single quoted string (an
#: unterminated quote takes the rest of the command, it never raises), a redirection such as `2>&1`
#: or `&>` (whose `&` is NOT a separator), or plain characters. A backslash is an ordinary
#: character, because on Windows it separates path components. Anything else (an exotic space) is
#: skipped by `finditer`, which acts as a token boundary.
_SCAN = re.compile(
    r"""(?P<sep>&&|\|\||;|\||\n|\r|&(?!>))
    |(?P<ws>[ \t\f\v]+)
    |(?P<word>(?:"[^"]*"?|'[^']*'?|[<>]+&?|&(?=>)|[^\s"'|;&<>]+)+)
    """,
    re.VERBOSE,
)
#: The pieces of one word: a quoted string (quotes dropped) or an unquoted run.
_ATOM = re.compile(r"\"([^\"]*)\"?|'([^']*)'?|([^\"']+)")


class Segment(NamedTuple):
    """One simple command of a command line: its program (normalised) and the tokens after it."""

    program: str
    args: tuple[str, ...]


def _unquote(word: str) -> str:
    return "".join(m.group(m.lastindex or 3) or "" for m in _ATOM.finditer(word))


def _program(token: str) -> str:
    """The basename of `token`, split on both `/` and `\\`, without `.exe`, lowercased."""
    return _EXE_SUFFIX.sub("", _PATH_SEPARATOR.split(token)[-1]).strip().lower()


def _segment(tokens: list[str]) -> Segment | None:
    for index, token in enumerate(tokens):
        if token.lower() in _WRAPPERS or _ASSIGNMENT.match(token):
            continue
        program = _program(token)
        return Segment(program, tuple(tokens[index + 1 :])) if program else None
    return None


def parse_command(command: str) -> list[Segment]:
    """The simple commands of `command`, split on `&&`, `||`, `;`, `|`, a lone `&` and newlines.

    Quote aware: a quoted token holding spaces is one token and its quotes are removed, and a
    separator inside quotes does not split. Not a shell parser (no escapes, no substitutions, no
    here documents), and it does not need to be: a trigger names a program, and a wrong guess only
    costs one injection that did not happen. A segment with no program (`& ` alone, a bare
    assignment) is dropped. Never raises.
    """
    segments: list[Segment] = []
    tokens: list[str] = []
    text = command[:MAX_COMMAND_CHARS] if isinstance(command, str) else ""
    for match in _SCAN.finditer(text):
        word = match.group("word")
        if word is not None:
            tokens.append(_unquote(word))
        elif match.group("sep") is not None:
            segment = _segment(tokens)
            if segment is not None:
                segments.append(segment)
            tokens = []
    segment = _segment(tokens)
    if segment is not None:
        segments.append(segment)
    return segments


def command_programs(command: str) -> list[str]:
    """The program of each simple command in `command`, in order (duplicates kept)."""
    return [segment.program for segment in parse_command(command)]


def repository_name(cwd: str) -> str | None:
    """The name of the repository `cwd` is inside, or `None`. Never raises.

    Walks up from `cwd` to the FIRST `.git` and stops there. A `.git` directory gives its parent's
    name. A `.git` FILE is read: `gitdir: <main>/.git/worktrees/<name>` (a linked worktree) gives
    the name of `<main>`, so every worktree of one repository is one project; any other well-formed
    `gitdir:` (a submodule, a separate git dir) gives the checkout's own name. A `.git` file that is
    unreadable or malformed gives `None` rather than a guess from a higher directory. Paths are
    taken as written, never resolved, so a network path costs no more than the stats it needs.
    """
    if not isinstance(cwd, str) or not cwd.strip():
        return None
    try:
        start = Path(os.path.abspath(cwd))  # absolute so '.' has parents; symlinks are not resolved
        if not start.is_dir():
            return None
        for directory in (start, *start.parents):
            dot_git = directory / ".git"
            if dot_git.is_dir():
                return directory.name or None
            if dot_git.is_file():
                return _name_from_gitdir_file(directory, dot_git)
    except (OSError, ValueError):
        return None
    except Exception:  # BROAD-CATCH: fail-open
        return None
    return None


def _name_from_gitdir_file(directory: Path, dot_git: Path) -> str | None:
    """The repository a `.git` file points at; the caller catches unreadable and undecodable."""
    with dot_git.open("rb") as handle:
        first = handle.read(4096).decode("utf-8").splitlines()[:1]
    if not first or not first[0].startswith("gitdir:"):
        return None
    target = first[0][len("gitdir:") :].strip()
    if not target:
        return None
    if not os.path.isabs(target):
        target = os.path.normpath(os.path.join(directory, target))
    parts = [part for part in _PATH_SEPARATOR.split(target) if part]
    for i in range(len(parts) - 1, 0, -1):
        if parts[i] == "worktrees" and parts[i - 1] == ".git":
            return parts[i - 2] if i >= 2 else None
    return directory.name or None


def repository_scope(cwd: str) -> str | None:
    """The project a `project:` scope is compared with: the origin remote's `owner/name`, else
    the repository folder's name (`repository_name`), else None. Never raises.

    The remote, not the folder name, is the boundary (owner decision, 2026-11-04): a fork, a
    scratch clone or another owner's project with the same folder name must not receive a
    project's curated operational entries. Read from git's own config file, with no subprocess,
    because this runs on every shell call. A checkout with no origin remote falls back to its
    folder name, which is all it has.
    """
    name = repository_name(cwd)
    if name is None:
        return None
    try:
        identity = _origin_identity(Path(os.path.abspath(cwd)))
    except Exception:  # BROAD-CATCH: fail-open
        identity = None
    return identity or name


def _origin_identity(start: Path) -> str | None:
    """`owner/name` of the `origin` remote of the repository holding `start`, or None."""
    for directory in (start, *start.parents):
        dot_git = directory / ".git"
        if dot_git.is_dir():
            git_dir = dot_git
            break
        if dot_git.is_file():
            with dot_git.open("rb") as handle:
                first = handle.read(4096).decode("utf-8").splitlines()[:1]
            if not first or not first[0].startswith("gitdir:"):
                return None
            target = first[0][len("gitdir:") :].strip()
            git_dir = Path(target if os.path.isabs(target) else os.path.join(directory, target))
            break
    else:
        return None
    common = git_dir / "commondir"
    if common.is_file():
        raw = common.read_text(encoding="utf-8").strip()
        git_dir = Path(raw if os.path.isabs(raw) else os.path.join(git_dir, raw))
    config = git_dir / "config"
    if not config.is_file():
        return None
    in_origin = False
    with config.open("rb") as handle:
        text = handle.read(256 * 1024).decode("utf-8", "replace")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_origin = stripped.replace(" ", "") in ('[remote"origin"]',)
            continue
        if in_origin and stripped.split("=", 1)[0].strip().lower() == "url" and "=" in stripped:
            from .config import repo_identity

            return repo_identity(stripped.split("=", 1)[1].strip())
    return None


def in_scope(entry: Entry, project: str | None) -> bool:
    """`global` is always in scope; `project:<name>` only when `name` is the current project.

    `project` is `repository_scope`'s answer: `owner/name` for a checkout with an origin remote,
    so an entry for a project with a remote is scoped `project:owner/name`, written exactly as
    the remote spells it (the comparison is case-sensitive, as it always was).
    """
    if entry.scope == "global":
        return True
    prefix = "project:"
    if project is None or not entry.scope.startswith(prefix):
        return False
    return entry.scope[len(prefix) :] == project


def _names_host(alias: str, args: tuple[str, ...]) -> bool:
    """True when an argument is `alias`, `alias:<path>`, or either of those after `user@`.

    `user@` is split off only from the part BEFORE the first colon, so an `@` in the path part
    (`examplehost:/var/x@1`) neither hides a host nor invents one (`other:/x@examplehost`).
    """
    wanted = alias.casefold()
    return any(arg.partition(":")[0].rpartition("@")[2].casefold() == wanted for arg in args)
