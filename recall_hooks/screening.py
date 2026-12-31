"""What must not leave the machine, decided before anything does.

⛔ **This does NOT rewrite anything, and that is the design rather than a limitation.**
`docs/SECURITY_MODEL.md` states RE-call's position plainly: *"RE-call does not redact, encrypt, or
classify any of it: a chunk goes in exactly as written and comes back exactly as written"*, and
its remedy for a corpus holding something sensitive is that *"that content should not be indexed
in the first place"*. A redactor would contradict that, would break `hosted.py`'s rule that nothing
under a memory root is ever modified, and would silently damage the memory it is meant to protect:
a memo whose credential has been replaced by `***` is a memo whose meaning is now wrong, and
nobody would ever know, because the original is gone.

So this REFUSES a file and names why. The file stays exactly where it is, the rest of the sync
proceeds, and the person decides. Withholding is recoverable; rewriting is not.

**Nothing here imports `recall`, or anything but the standard library and `recall_rules`.** Same
rule as the rest of the package. `recall_rules` itself imports only the standard library, which the
import-linter contract `shared-rules-import-no-other-package` and
`test_the_shared_rules_package_imports_only_the_standard_library` enforce.

The credential rules it screens with, and the `normalise` step that makes it screen the text
the server will store, live in `recall_rules`, which the decision ledger's review
mode and the source policy's `secret` rule read too.
"""

from __future__ import annotations

from pathlib import Path

from recall_rules import Finding, secrets_in


def screen_file(path: Path) -> list[Finding]:
    """Findings for one file, read here.

    ⚠️ Prefer `secrets_in` on text you have ALREADY read when you also intend to upload that
    file: reading it here and again at upload time leaves a window in which the content can
    change, and `hosted.scan` therefore screens the buffer it hashed rather than calling this.
    This entry point is for standalone use over a corpus nobody is uploading.

    An unreadable file yields no findings, and the CALLER must not read that as "clean": see
    `hosted.scan`, which records an unreadable file rather than dropping it.
    """
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    return secrets_in(text)


def screen(changes: list) -> tuple[list, dict[str, list[Finding]]]:
    """Split planned uploads into those that may leave the machine and those that may not.

    Takes and returns `hosted.Change` objects, typed loosely so this module imports nothing from
    `hosted` and can be run over any corpus on its own. A change carrying already-read `text`
    is screened from that buffer; otherwise the file is read here.

    Order is preserved for the allowed ones, because this must be a pure filter over its input:
    the caller rebuilds a mapping from the result and only then hands it to `plan`, which is what
    batches against the server's limits.
    """
    allowed: list = []
    withheld: dict[str, list[Finding]] = {}
    for change in changes:
        text = getattr(change, "text", None)
        findings = secrets_in(text) if text is not None else screen_file(Path(change.path))
        if findings:
            withheld[change.name] = findings
        else:
            allowed.append(change)
    return allowed, withheld


def summarise(withheld: dict[str, list[Finding]]) -> str:
    """One line per withheld file, for a person. Never includes the matched text."""
    lines = []
    for name in sorted(withheld):
        detail = "; ".join(str(finding) for finding in withheld[name])
        lines.append(f"  {name}: {detail}")
    return "\n".join(lines)
