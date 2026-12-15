"""What `recall rewrite plan|verify|reject|apply` prints and how it exits, line for line.

`tests/test_cli_rewrite.py` pins the behaviour of each verb; these pin the exact lines, including
the branches no corpus there reaches (a BLOCKED single valued key, an unreadable memo under
`verify`, selection by `--claim`), so a change to how `_run_rewrite` is organised cannot change a
line a reviewer reads or a script parses. Every expected value is a literal observed line.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import recall.rewrite as rewrite
from recall.cli import build_parser, main
from recall.cli_commands import extract_rewrite, rewrite_cmd
from recall.reasoning_proposals._arbiter import ARBITER_RULE_ID

OLD = "old_2026-01-01.md"
NEW = "new_2026-02-01.md"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setenv("RECALL_TRUTH_EXTRACTION", "1")
    for name in ("RECALL_TRUTH_EXTRACTION_ENGINE", "RECALL_EXTRACTION_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _proposal(pid: str, subject: str, obj: str, **extra: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "id": pid,
        "proposed_relation": "supersedes",
        "subject_id": subject,
        "object_id": obj,
        "explanation": f"because {pid}",
        "rule_id": "deterministic",
        "metadata": {},
    }
    values.update(extra)
    return SimpleNamespace(**values)


def test_rewrite_parser_registration_preserves_handler_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#rewrite-parser-preserves-handler-helpers."""
    monkeypatch.setattr(rewrite_cmd, "_declared_state", lambda root, proposal: None)
    monkeypatch.setattr(rewrite_cmd, "_rejected_claims", lambda ledger: frozenset())
    handlers = rewrite_cmd._declared_state, rewrite_cmd._rejected_claims
    assert handlers != (extract_rewrite._declared_state, extract_rewrite._rejected_claims)

    build_parser("rewrite")

    assert (rewrite_cmd._declared_state, rewrite_cmd._rejected_claims) == handlers


def test_plan_prints_every_mark_with_its_lines(tmp_path: Path, monkeypatch, capsys) -> None:
    """Red proof: red_proofs.toml#rewrite-plan-blocked-reads-as-review"""
    proposals = [
        _proposal("ip_rejected", "a.md", "b.md"),
        _proposal("ip_declared", "c.md", "d.md"),
        _proposal("ip_blocked", "e.md", "f.md", proposed_relation="declares_validity"),
        _proposal("ip_empty", "g.md", "h.md"),
        _proposal(
            "ip_review", "i.md", "j.md", rule_id=ARBITER_RULE_ID,
            metadata={"quote_older": "the  old\nline", "quote_newer": "x" * 250},
        ),
    ]
    states = {
        "ip_declared": ("declared", "d.md", "c.md"),
        "ip_blocked": ("blocked", "f.md", "2026-01-01"),
        "ip_empty": ("blocked", "h.md", ""),
    }

    def corpus_proposals(root, glob, *, on_arbiter_run):  # noqa: ANN001, ANN202 (a double of rewrite.corpus_proposals)
        on_arbiter_run(SimpleNamespace(summary=lambda: "arbiter: 1 proposed"))
        return proposals

    monkeypatch.setattr(rewrite, "corpus_proposals", corpus_proposals)
    monkeypatch.setattr(rewrite_cmd, "_declared_state", lambda root, p: states.get(p.id))
    monkeypatch.setattr(
        rewrite_cmd,
        "_rejected_claims",
        lambda ledger: frozenset({"claim_1e33925ae3b5a00548f2de7680349877"}),
    )

    main(["rewrite", "plan", str(tmp_path)])

    out, err = capsys.readouterr()
    assert err == "arbiter: 1 proposed\n"
    assert out.splitlines() == [
        "  REJECTED ip_rejected  supersedes",
        "      a.md -> b.md",
        "      because ip_rejected",
        "      claim claim_1e33925ae3b5a00548f2de7680349877",
        "  DECLARED ip_declared  supersedes",
        "      c.md -> d.md",
        "      because ip_declared",
        "      claim claim_7b188854586e2e7507980207979b4eda",
        "  BLOCKED  ip_blocked  declares_validity",
        "      blocked: f.md already declares '2026-01-01', and the key holds one value; "
        "apply refuses until that line is changed",
        "      e.md -> f.md",
        "      because ip_blocked",
        "      claim claim_4f32ff2045fb8e0d80c31f755034dd45",
        "  BLOCKED  ip_empty  supersedes",
        "      blocked: h.md declares the key with no value, which says it holds none; "
        "apply refuses until that line is changed",
        "      g.md -> h.md",
        "      because ip_empty",
        "      claim claim_7b175af43964d29b563e1e03c81ee52b",
        "  review   ip_review  supersedes",
        "      i.md -> j.md",
        "      because ip_review",
        '      older: "the old line"',
        '      newer: "' + "x" * 200 + '"',
        "      claim claim_c184844b4834c89ab2adfa20f1495ac1",
        "",
        "5 proposal(s)",
        "dry run \N{EM DASH} nothing written. Declare one with `recall rewrite apply`.",
    ]


def test_verify_reports_an_unreadable_memo_and_counts_only_edges(tmp_path: Path, capsys) -> None:
    """Red proof: red_proofs.toml#rewrite-verify-hides-an-unreadable-memo"""
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe not utf-8")
    (tmp_path / "good.md").write_text("---\nsupersedes: gone.md\n---\nbody\n", encoding="utf-8")
    assert _exit(["rewrite", "verify", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "  UNREADABLE bad.md: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
        "  UNRESOLVED good.md: supersedes 'gone.md', which is not in the corpus",
        "",
        "1 unresolved edge(s)",
    ]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / OLD).write_text("# old\n\nThe original call.\n", encoding="utf-8", newline="\n")
    (tmp_path / NEW).write_text(
        f"# new\n\nThis memo supersedes {OLD} after review.\n", encoding="utf-8", newline="\n"
    )
    return tmp_path


def _exit(argv: list[str]) -> int:
    """The exit code `main(argv)` ends with: 0 when it returns, the code when it exits."""
    try:
        main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_a_claim_is_previewed_rejected_and_then_refused(corpus: Path, capsys) -> None:
    """Red proof: red_proofs.toml#rewrite-apply-preview-ignores-a-rejection"""
    [proposal] = [p for p in rewrite.corpus_proposals(corpus) if p.proposed_relation == "supersedes"]
    claim = "claim_79abc6e44e9f96bc735dfc3433726bc5"
    human = ["--reviewer", "gde", "--note", "read both"]

    assert _exit(["rewrite", "apply", str(corpus), "--claim", claim, *human]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"  {NEW}: + supersedes: {OLD}  (in the frontmatter block)",
        "dry run \N{EM DASH} nothing written. Re-run with --apply to write this edge.",
    ]

    assert _exit(["rewrite", "reject", str(corpus), "--claim", claim, *human]) == 0
    assert capsys.readouterr().out == f"recorded gde's rejection of {proposal.id} as claim {claim}\n"

    assert _exit(["rewrite", "apply", str(corpus), "--proposal", proposal.id, *human]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"  {NEW}: + supersedes: {OLD}  (in the frontmatter block)",
        f"not written: claim {claim} was already rejected by a reviewer",
    ]

    assert _exit(["rewrite", "apply", str(corpus), "--claim", "claim_nope", *human]) == 2
    assert capsys.readouterr().err == (
        f"recall rewrite: no claim 'claim_nope' in {corpus}. "
        f"Run `recall rewrite plan {corpus}` to list them.\n"
    )
