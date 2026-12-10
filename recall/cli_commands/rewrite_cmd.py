"""Parser and handlers for filesystem-only claim review and rewrite."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from recall.lint import DEFAULT_GLOB

if TYPE_CHECKING:
    from datetime import datetime

    from recall.reasoning_proposals.types import InferenceProposal

def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_rewrite(sub)


def _register_rewrite(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # No `_opens_db` here either: review and declaration are filesystem work.
    p_rewrite = sub.add_parser(
        "rewrite",
        help="review extracted claims and declare accepted ones in corpus frontmatter",
    )
    p_rewrite.set_defaults(func=_cmd_rewrite)
    rewrite_sub = p_rewrite.add_subparsers(dest="rewrite_cmd", required=True)

    _plan_blurb = "Show every proposal the corpus states, and change nothing."
    p_rw_plan = rewrite_sub.add_parser("plan", help=_plan_blurb, description=_plan_blurb)
    p_rw_plan.add_argument("path")
    p_rw_plan.add_argument("--glob", default=DEFAULT_GLOB)

    _apply_blurb = (
        "Declare ONE reviewed proposal in its memo. DRY RUN by default: it prints the plan and "
        "changes nothing unless --apply is given. --reviewer and --note are required because "
        "nothing reaches corpus metadata without a named human."
    )
    p_rw_apply = rewrite_sub.add_parser("apply", help=_apply_blurb, description=_apply_blurb)
    p_rw_apply.add_argument("path")
    p_rw_apply.add_argument("--glob", default=DEFAULT_GLOB)
    # Either identity, but one of them. `--claim` exists because `recall_rewrite_plan` over MCP
    # derives proposals from the STORE graph while this command derives them from the
    # filesystem extractor, and an id hashes in provider, tenant, generation and pipeline: the
    # two id spaces are disjoint, so every id that surface emits is one `--proposal` refuses.
    # Claim keys are generation independent, which is also why the rejection ledger uses them.
    _apply_id = p_rw_apply.add_mutually_exclusive_group(required=True)
    _apply_id.add_argument("--proposal", help="the proposal id to declare")
    _apply_id.add_argument(
        "--claim", help="the claim key to declare, as reported by recall_rewrite_plan over MCP"
    )
    p_rw_apply.add_argument(
        "--reviewer", required=True, help="identity of the human accepting this proposal"
    )
    p_rw_apply.add_argument(
        "--note", required=True, help="why it was accepted; kept in the audit record"
    )
    p_rw_apply.add_argument(
        "--apply", action="store_true", help="actually write the edit to the memo file"
    )

    # `reject` takes a PATH, which the original design sketch did not. The ledger is keyed by
    # CLAIM (relation plus the two normalised document names), deliberately not by proposal id,
    # because ids hash in the generation and would forget every rejection at the next re-index.
    # Resolving an id to a claim key therefore needs the corpus.
    _reject_blurb = (
        "Record a human's refusal so the proposal does not resurface. Needs the corpus, "
        "because the ledger is keyed by claim rather than by proposal id."
    )
    p_rw_reject = rewrite_sub.add_parser("reject", help=_reject_blurb, description=_reject_blurb)
    p_rw_reject.add_argument("path")
    p_rw_reject.add_argument("--glob", default=DEFAULT_GLOB)
    _reject_id = p_rw_reject.add_mutually_exclusive_group(required=True)
    _reject_id.add_argument("--proposal")
    _reject_id.add_argument("--claim", help="the claim key, as reported by recall_rewrite_plan")
    p_rw_reject.add_argument("--reviewer", required=True)
    p_rw_reject.add_argument("--note", required=True)

    _verify_blurb = "Check that every declared supersedes edge still resolves to one file."
    p_rw_verify = rewrite_sub.add_parser(
        "verify", help=_verify_blurb, description=_verify_blurb
    )
    p_rw_verify.add_argument("path")
    p_rw_verify.add_argument("--glob", default=DEFAULT_GLOB)


def _rejected_claims(ledger_path: Path) -> frozenset[str]:
    """Every claim key a human has rejected, read without creating the ledger.

    Returns an empty set when the sidecar does not exist: nothing has been rejected yet. A
    ledger that exists but cannot be read is a different matter and propagates, because it
    might hold a rejection for the very claim being asked about.
    """
    import sqlite3

    if not ledger_path.exists():
        return frozenset()
    try:
        with sqlite3.connect(f"file:{ledger_path}?mode=ro", uri=True) as conn:
            return frozenset(
                row[0] for row in conn.execute("SELECT claim_key FROM rejected_claims")
            )
    except sqlite3.Error as exc:
        from recall.rewrite import RewriteRefused

        raise RewriteRefused(
            f"rejection ledger at {ledger_path} could not be read: {exc}"
        ) from exc


def _declared_state(root: Path, proposal: object) -> tuple[str, str, str] | None:
    """`("declared" | "blocked", file, existing value)`, or None when the memo is free.

    "declared" means the memo already states THIS edge, so it needs no second review. "blocked"
    means it states the same single-valued key with a DIFFERENT value, so `apply` refuses until
    a human changes the existing line. `supersedes` holds several values, so for it a different
    reference is neither: the memo is free to declare it too, and only membership counts.
    The marks used to be one, because only the key's presence was checked. On a live run of
    the supersession arbiter over a 717-memo store that showed 18 of 49 proposals as "DECLARED"
    while each named a memo nobody had declared, so the reviewer was told the work was done.
    """
    from recall.document import parse_document
    from recall.frontmatter import supersedes_key, supersedes_targets, writable_reference
    from recall.rewrite import RewriteRefused, _resolve, destination, route_relation

    try:
        routed = route_relation(
            proposal.proposed_relation,  # type: ignore[attr-defined]  # duck-typed proposal compatibility seam
            proposal.subject_id,  # type: ignore[attr-defined]  # duck-typed proposal compatibility seam
            proposal.object_id,  # type: ignore[attr-defined]  # duck-typed proposal compatibility seam
        )
        if destination(routed.key) != "frontmatter":
            # A derived-block key is multi valued for `contradicts` and `same_entity`, so
            # "already there" is not a property of the key alone. Left to the write path.
            return None
        corpus_root = root if root.is_dir() else root.parent
        path = corpus_root / routed.edit_file
        if not path.is_file():
            # Falls back to the write path's OWN resolution, for the corpus names that are not
            # usable relative paths. A memo whose filename is not valid UTF-8 is named by the
            # stand-in `encodable_name` returns, so the join above opens nothing and every run
            # re-offered an edge that memo already declares as unreviewed work. A queue that
            # never converges is the defect DECLARED exists to prevent. The join stays first
            # because this runs once per proposal and `_resolve` walks the whole corpus.
            path = corpus_root / _resolve(corpus_root, routed.edit_file)
        meta = parse_document(path.read_text(encoding="utf-8-sig")).meta
    except (RewriteRefused, UnicodeDecodeError, OSError):
        return None
    if routed.key not in meta:
        return None
    wanted = writable_reference(routed.value)
    if routed.key == "supersedes":
        # Compared as `lint` and the store resolve it: `name`, `name.md` and `[[name]]` agree.
        declared = supersedes_targets(meta[routed.key])
        if supersedes_key(wanted) in {supersedes_key(item) for item in declared}:
            return ("declared", routed.edit_file, ", ".join(declared))
        if declared:
            return None  # another reference: an addition, not a conflict
        return ("blocked", routed.edit_file, "")  # `supersedes:` declaring nothing
    existing = str(meta[routed.key])
    same = existing.strip() == wanted.strip()
    return ("declared" if same else "blocked", routed.edit_file, existing)


def _cmd_rewrite(args: argparse.Namespace) -> None:
    from recall.rewrite import RewriteRefused

    # `required=True` is satisfied by `--reviewer ""`. The gate at the parser is the first
    # half; this is the second. A gate a caller passes by typing nothing is a field, not a
    # person, and this is the one command in the library that edits a user's own memos.
    for field in ("reviewer", "note"):
        value = getattr(args, field, None)
        if value is not None and not value.strip():
            print(f"recall rewrite: --{field} must not be empty", file=sys.stderr)
            raise SystemExit(2)
    try:
        _run_rewrite(args)
    except RewriteRefused as exc:
        print(f"recall rewrite: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _run_rewrite(args: argparse.Namespace) -> None:
    """`recall rewrite plan|apply|reject|verify`. Filesystem only; never opens the database.

    Proposals are re-derived from the corpus on every verb rather than stored, because a
    proposal is a reading of the corpus as it stands now. See `rewrite.corpus_proposals`.
    """
    from datetime import datetime, timezone

    from recall.rewrite import claim_key, corpus_proposals, default_ledger_path, shared_stems

    root = Path(args.path)
    if not root.exists():
        print(f"recall rewrite: no such path: {root}", file=sys.stderr)
        raise SystemExit(2)

    if args.rewrite_cmd == "verify":
        _rewrite_verify(root, args.glob)
        return

    # `RewriteRefused` is caught by the `_cmd_rewrite` wrapper above, which turns it into the
    # same `recall rewrite: <reason>` and exit 2. Catching it again here only risked the two
    # disagreeing, and the local handler referenced a name this function never imported.
    # The arbiter's account goes to stderr, so the listing on stdout keeps its shape. It is
    # printed on every verb because every verb re-derives, and a re-run that called the model
    # (an evicted cache, a changed memo) costs money the reviewer should see being spent.
    proposals = corpus_proposals(
        root, args.glob, on_arbiter_run=lambda run: print(run.summary(), file=sys.stderr)
    )
    ledger_path = default_ledger_path(root if root.is_dir() else root.parent)
    # Names other memos share keep their folder in a claim's key (`rewrite.claim_key`).
    shared = shared_stems(root if root.is_dir() else root.parent)

    if args.rewrite_cmd == "plan":
        _rewrite_plan(root, proposals, ledger_path, shared)
        return

    chosen = _chosen_proposal(args, root, proposals, shared)
    now = datetime.now(timezone.utc)
    claim = claim_key(chosen.proposed_relation, chosen.subject_id, chosen.object_id, shared=shared)

    if args.rewrite_cmd == "reject":
        _rewrite_reject(args, chosen, claim, ledger_path, now)
        return
    _rewrite_apply(args, root, chosen, claim, ledger_path, shared, now)


def _rewrite_verify(root: Path, glob: str) -> None:
    """`recall rewrite verify`: every declared supersedes edge resolves to exactly one file.

    The check `recall lint` makes, scoped to what this command writes: a declared edge whose
    target does not resolve is the defect `supersedes_key` exists for, and it is exactly what a
    bad rewrite would leave behind.
    """
    from recall.document import parse_document
    from recall.frontmatter import supersedes_key, supersedes_targets

    corpus_root = root if root.is_dir() else root.parent
    try:
        corpus_paths = sorted(corpus_root.glob(glob))
    except (ValueError, NotImplementedError, OSError) as exc:
        print(f"recall rewrite: --glob {glob!r}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    # Checking ONE memo still resolves against the corpus it lives in; scoping the corpus
    # to the single file reported every edge that does resolve as unresolved.
    paths = corpus_paths if root.is_dir() else [root]

    def _rel(path: Path) -> str:
        try:
            return path.relative_to(corpus_root).as_posix()
        except ValueError:
            return path.name

    # A LIST per key, not a single name. Overwriting collapsed `legal/old.md` and
    # `eng/old.md` onto one entry, so an edge naming `old.md` was reported as resolved
    # when it resolves to two files and therefore to none: `lint` calls that
    # `ambiguous-supersedes-target` and `_resolve` refuses to write it.
    by_key: dict[str, list[str]] = {}
    for path in corpus_paths:
        if path.is_file():
            by_key.setdefault(supersedes_key(path.name), []).append(_rel(path))

    unresolved = 0
    for path in paths:
        if not path.is_file():
            continue
        try:
            meta = parse_document(path.read_text(encoding="utf-8-sig")).meta
        except (UnicodeDecodeError, OSError) as exc:
            print(f"  UNREADABLE {_rel(path)}: {exc}")
            continue
        # Every declared reference: the key may hold several, and a memo whose list
        # held one unresolved name used to be skipped and counted as clean.
        for target in supersedes_targets(meta.get("supersedes")):
            matches = by_key.get(supersedes_key(target), [])
            if not matches:
                print(
                    f"  UNRESOLVED {_rel(path)}: supersedes {target!r}, "
                    f"which is not in the corpus"
                )
                unresolved += 1
            elif len(matches) > 1:
                print(
                    f"  AMBIGUOUS {_rel(path)}: supersedes {target!r}, which matches "
                    f"{len(matches)} files: {', '.join(matches)}"
                )
                unresolved += 1
    print(f"\n{unresolved} unresolved edge(s)")
    if unresolved:
        raise SystemExit(1)


def _rewrite_plan(
    root: Path,
    proposals: Sequence[InferenceProposal],
    ledger_path: Path,
    shared: frozenset[str],
) -> None:
    """`recall rewrite plan`: list every proposal with its mark, and write nothing."""
    # Read WITHOUT creating the ledger. Opening it for write made `plan` create
    # `<root>/.recall/rejections.sqlite3` while printing "nothing written", and made the
    # command fail outright on a corpus the user cannot write to. A plan is a listing, not
    # a decision, so a missing ledger simply means nothing has been rejected yet.
    rejected = _rejected_claims(ledger_path)
    for proposal in proposals:
        _print_plan_entry(root, proposal, rejected, shared)
    print(f"\n{len(proposals)} proposal(s)")
    print("dry run — nothing written. Declare one with `recall rewrite apply`.")


def _print_plan_entry(
    root: Path,
    proposal: InferenceProposal,
    rejected: frozenset[str],
    shared: frozenset[str],
) -> None:
    """One proposal of `recall rewrite plan`: its mark, its edge, its reason and its claim."""
    from recall.reasoning_proposals._arbiter import ARBITER_RULE_ID
    from recall.rewrite import claim_keys

    keys = claim_keys(proposal.proposed_relation, proposal.subject_id, proposal.object_id, shared)
    claim = keys[0]
    state = _declared_state(root, proposal)
    if any(key in rejected for key in keys):
        mark = "REJECTED"
    elif state is not None and state[0] == "declared":
        # Otherwise an accepted proposal reappears every run, indistinguishable from
        # unreviewed work. It needs no storage: the corpus file already states it.
        mark = "DECLARED"
    elif state is not None:
        mark = "BLOCKED "
    else:
        mark = "review  "
    print(f"  {mark} {proposal.id}  {proposal.proposed_relation}")
    if mark == "BLOCKED " and state is not None:
        _, edit_file, existing = state
        if existing:
            print(
                f"      blocked: {edit_file} already declares {existing!r}, and the "
                "key holds one value; apply refuses until that line is changed"
            )
        else:
            print(
                f"      blocked: {edit_file} declares the key with no value, which "
                "says it holds none; apply refuses until that line is changed"
            )
    print(f"      {proposal.subject_id} -> {proposal.object_id}")
    print(f"      {proposal.explanation}")
    if proposal.rule_id == ARBITER_RULE_ID:
        # The quotes ARE the evidence: a reviewer should be able to decide from two lines.
        for label, key in (("older", "quote_older"), ("newer", "quote_newer")):
            quote = " ".join(str(proposal.metadata.get(key, "")).split())
            print(f"      {label}: \"{quote[:200]}\"")
    # Printed so a plan from THIS command and a plan from `recall_rewrite_plan` over
    # MCP name the same thing. Their proposal ids never match; their claim keys do,
    # except for a memo whose name another memo shares: the MCP key is still the
    # file-name one, which `--claim` also accepts.
    print(f"      claim {claim}")


def _chosen_proposal(
    args: argparse.Namespace,
    root: Path,
    proposals: Sequence[InferenceProposal],
    shared: frozenset[str],
) -> InferenceProposal:
    """The one proposal `--claim` or `--proposal` names; exit 2 when the corpus has none."""
    from recall.rewrite import claim_keys

    wanted = getattr(args, "claim", None)
    if wanted:
        chosen = next(
            (
                p
                for p in proposals
                if wanted in claim_keys(p.proposed_relation, p.subject_id, p.object_id, shared)
            ),
            None,
        )
    else:
        chosen = next((p for p in proposals if p.id == args.proposal), None)
    if chosen is None:
        given = f"claim {wanted!r}" if wanted else f"proposal {args.proposal!r}"
        print(
            f"recall rewrite: no {given} in {root}. "
            f"Run `recall rewrite plan {root}` to list them.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return chosen


def _rewrite_reject(
    args: argparse.Namespace,
    chosen: InferenceProposal,
    claim: str,
    ledger_path: Path,
    now: datetime,
) -> None:
    """`recall rewrite reject`: record a named human's refusal of one claim."""
    from recall.rewrite import RejectionLedger

    with RejectionLedger(ledger_path) as ledger:
        ledger.reject(
            claim, reviewer_id=args.reviewer, reason=args.note, rejected_at=now
        )
    print(f"recorded {args.reviewer}'s rejection of {chosen.id} as claim {claim}")


def _rewrite_apply(
    args: argparse.Namespace,
    root: Path,
    chosen: InferenceProposal,
    claim: str,
    ledger_path: Path,
    shared: frozenset[str],
    now: datetime,
) -> None:
    """`recall rewrite apply`: preview one reviewed edge, and write it only under `--apply`."""
    from recall.promotion import (
        accept_reviewed_proposal,
        promote_accepted_proposal,
        review_proposal,
    )
    from recall.rewrite import RejectionLedger, apply_rewrite, claim_keys, plan_rewrite

    reviewed = review_proposal(
        chosen, reviewer_id=args.reviewer, reviewed_at=now, audit_note=args.note
    )
    fact = promote_accepted_proposal(accept_reviewed_proposal(reviewed), promoted_at=now)
    plan = plan_rewrite(root, fact)
    print(f"  {plan.edit_file}: + {plan.key}: {plan.value}  (in the {plan.block} block)")
    if not args.apply:
        # Dry run by DEFAULT: this edits the user's own documents, and a tool that rewrites
        # your memory the first time you try it has earned distrust.
        #
        # The ledger is consulted HERE, not only under --apply. Skipping it meant the preview
        # of an already rejected claim printed "Re-run with --apply to write this edge", and
        # --apply then refused it: a preview that promises a write the real run declines.
        rejected = _rejected_claims(ledger_path)
        if any(key in rejected for key in claim_keys(chosen.proposed_relation, chosen.subject_id, chosen.object_id, shared)):
            print(f"not written: claim {claim} was already rejected by a reviewer")
            raise SystemExit(1)
        print("dry run — nothing written. Re-run with --apply to write this edge.")
        return
    with RejectionLedger(ledger_path) as ledger:
        result = apply_rewrite(root, fact, ledger=ledger, apply=True)
    if result.written:
        print("written")
        return
    # Non-zero when nothing was written. Exiting 0 on a refusal left a script unable to tell a
    # completed declaration from a declined one. 2 stays reserved for a `RewriteRefused`: a caller
    # error, or an edge that would close a supersession cycle (see `apply_rewrite`).
    print(f"not written: {result.refusal}")
    raise SystemExit(1)


