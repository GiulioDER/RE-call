from __future__ import annotations


import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from recall._env import runtime_environment
from recall.answerability import (
    Transport,
    admitted,
    answerability_mode,
    judged,
    judged_bundle,
    resolve_answerability_judge,
)
from recall.delivery import delivered_hit, delivery_logging_enabled, record_delivery
from recall.relative_dates import relative_dates_enabled
from recall.retriever import DocumentExpansionPolicy
from recall.runtime_route import RuntimeRoute
from recall.source_scope import Scope
from recall.backends import lite_route_refusal, open_legacy_store
from recall.store import PgVectorStore
from recall.support_model import answer_check
from recall.trust import terminal_safe, trusted_search
from recall.trust_policy import TrustRefusal
from recall.types import TrustedResult
from recall.translation import normalize_locale, provider_from_env, translate_for_display
from recall.security_policy import access_context_from_environment, load_source_policy, may_leave_host
from recall.cli_commands._shared import (
    EXIT_ABSTAINED,
    EXIT_OUT_OF_SCOPE,
    EXIT_REFUSED,
    CALIBRATION_DOC_URL,
    _cli_trust,
    _lite_read_embedder,
    _make_embedder,
    _print_result,
    _refuse_removed_entailment,
    _runtime_route,
)

def _register_search(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_search = sub.add_parser(
        "search",
        help="search the index",
        description=(
            "Query --table/--tenant through the trust layer, printing a verdict, confidence, "
            "cosine and provenance for every hit rather than a ranked list. A hit whose memo was "
            "retracted comes back marked `superseded`, and a query nothing answers well enough is "
            "ABSTAINed on with a reason. DEGRADED:INDEX_NOT_READY means this corpus has no "
            "calibration fitted to it, which is a statement about the corpus and not an error. "
            "UNCONFIRMED, with ok hits printed as ok?, means no positive judge verdict or qualifying "
            "near-miss coverage applies. Read the hit before relying on it. "
            "Exit 0 for an answer or a development diagnostic without abstention, 4 for abstention, "
            "5 for a trust refusal (including dependency failures in development mode), 6 when the question is "
            "out of scope, 1 for other errors, and 2 for usage. The refusal diagnostic starts with its code on stderr."
        ),
    )

    p_search.set_defaults(_opens_db=True, func=_cmd_search)
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument(
        "--evidence",
        action="store_true",
        help="also print the generator-neutral evidence bundle and the exact prompt it renders "
        "to, as JSON. Only verdict-ok hits enter the bundle; document expansion groups them "
        "in document order. An abstention produces an empty bundle. Additive: the normal "
        "listing is printed either way.",
    )
    p_search.add_argument(
        "--expand-documents",
        action="store_true",
        help="for relational queries, rerun calibrated retrieval inside the top source documents "
        "and assemble evidence in document order",
    )
    p_search.add_argument(
        "--sqlite-snapshot",
        type=Path,
        metavar="FILE",
        help="emit only a snapshot-checked evidence bundle and prompt for SQLite field notes",
    )
    p_search.add_argument(
        "--folder",
        help="restrict the search to one folder of the corpus and everything beneath it, named "
        "as it appears in a hit's `file` provenance (`python`, `python/lib`). `/` means the "
        "corpus root only. ⚠️ This is a HARD filter: a memo outside it is not ranked low, it is "
        "absent, so an over-narrow folder looks exactly like a corpus with no answer.",
    )
    p_search.add_argument(
        "--facet",
        help="restrict the search to documents declaring this `type:` in their frontmatter "
        "(feedback, project, reference, user). Case-insensitive. ⚠️ The facet is read at INDEX "
        "time, so a corpus indexed before this existed carries none and every facet filter "
        "returns nothing until it is rebuilt.",
    )
    p_search.add_argument(
        "--locale",
        help="optional presentation language for an additive localized display; canonical text "
        "and evidence remain unchanged",
    )

def _print_localized_result(result: TrustedResult, locale: str) -> None:
    """Print optional display translations without changing the canonical CLI result."""

    try:
        normalized = normalize_locale(locale)
        if normalized is None:
            return
        provider = provider_from_env()
        values, translated, warning = translate_for_display(
            [hit.chunk.text for hit in result.hits], normalized, provider
        )
    except ValueError as exc:
        raise SystemExit(f"translation: {exc}") from exc
    print(f"[localized:{normalized} provider={provider.name} translated={translated}]")
    if warning:
        print(f"  warning: {warning}")
    for hit, value in zip(result.hits, values, strict=True):
        print(f"  chunk_id={terminal_safe(hit.chunk.id)!r}  {terminal_safe(value)!r}")

def _print_evidence(
    result: TrustedResult, max_items: int, *, document_mode: bool = False,
    sqlite_snapshot: Path | None = None, judge: Transport | None = None,
) -> bool:
    """Print the evidence bundle and its exact prompt, then report CLI abstention.

    JSON, not prose, and that is a safety property rather than a formatting preference. Every
    string here is corpus-controlled, and `json.dumps` escapes control characters — so the ANSI
    payload `terminal_safe` strips from the human-readable listing above arrives as a literal
    `\\u001b` here instead of driving the terminal. The operator sees the byte that is actually in
    their corpus, which is what a debugging surface owes them.

    This is the CLI's whole exposure of `recall.evidence`: the bundle a generator would be given,
    plus `system` and `user` exactly as `render_evidence_prompt` produces them, so an operator can
    inspect the boundary without writing a program against the library.

    With a SQLite snapshot it emits only eligible field notes, with physical format corrections
    identified as observations from that snapshot.
    """
    from recall.evidence import (
        EvidencePolicy,
        build_evidence_bundle,
        render_evidence_prompt,
        render_snapshot_evidence_prompt,
    )

    # `max(1, ...)`: `-k` has no lower bound, and `EvidencePolicy` refuses `max_items < 1`, so
    # `recall search q -k 0 --evidence` raised an uncaught ValueError out of a dataclass
    # constructor. A CLI flag combination must not produce a traceback.
    bundle = build_evidence_bundle(
        result,
        EvidencePolicy(
            max_items=max(1, max_items),
            bundle_mode="document" if document_mode else "retrieval",
            relative_dates=relative_dates_enabled(runtime_environment()),
        ),
    )
    initial_decision = bundle.decision
    payload: dict[str, object] = {}
    if sqlite_snapshot is not None:
        from sqlite3 import Error as SQLiteError

        from recall.sqlite_rules import verify_sqlite_rules

        try:
            bundle, checks = verify_sqlite_rules(bundle, sqlite_snapshot)
        except (OSError, SQLiteError) as exc:
            raise SystemExit(f"recall search: SQLite snapshot verification could not complete: {exc}") from exc
        payload["snapshot_rule_checks"] = [asdict(check) for check in checks]
    # Judged last, on exactly the items printed: the cap, document selection and snapshot rule
    # checks all change which passages the bundle holds.
    bundle = judged_bundle(bundle, result.query, judge)
    render = render_evidence_prompt if sqlite_snapshot is None else render_snapshot_evidence_prompt
    system, user = render(bundle)
    printed = asdict(bundle)
    for item in printed["items"]:
        if item["dates"] is None:
            del item["dates"]
    payload.update(
        bundle=printed,
        answer_check=answer_check(
            bundle.decision == "answer", bundle.query_support, bundle.calibration_coverage
        ),
        prompt={"system": system, "user": user},
    )
    print(json.dumps(payload, indent=2, default=str))
    return result.abstained or (initial_decision == "answer" and bundle.decision == "abstain")

def refusal_message(exc: TrustRefusal) -> str:
    """Render a strict-mode refusal as the CLI error it is, rather than a traceback.

    A refusal is the gate working. Before this, `recall search` let `TrustRefusal` escape to the
    top of the interpreter, so the single most common outcome of a fresh install -- documented as
    exactly that on the troubleshooting page -- arrived as an eleven-frame Python traceback ending
    in `recall.trust_policy.TrustRefusal: INDEX_NOT_READY: refused in strict trust mode`. That
    reads as a crash in the tool, which is the opposite of what happened, and it buries the one
    line that says what to do next.

    Three things go in, and the choice of each is the point:

    - **The code, first and alone on its line.** `TrustFailureCode` is a published interface that
      callers automate on, and the spelling is pinned by test. Someone reading this error is one
      link away from the table in `docs/CALIBRATION.md` that explains it, printed by its
      published URL because the wheel ships no `docs/`.
    - **`exc.advice`**, which already exists for precisely this and states, per code, that no
      trustworthy decision was possible. That distinction -- the gate could not run, as against
      the gate ran and found nothing -- is the whole reason the codes exist, so it must survive
      into the operator-facing text rather than being paraphrased here.
    - **The identity**, because "which tenant, which generation" is the first question anyone
      asks and it is already on the exception.

    ⛔ **No corpus bytes, and that needs no filter here.** `TrustRefusal` is built only from
    fields the system controls: no chunk text, no source names, no preview, not even the query.
    This function cannot leak what it was never given, which is the property the exception was
    designed around and the reason it is safe to print in full.

    `terminal_safe` is still applied to the identifiers. They are system-controlled in the sense
    that matters for leakage, but `--tenant` is operator-supplied and a tenant name carrying
    `\\x1b[2K\\r` could erase the line it was printed on -- the same trick `terminal_safe` exists
    to stop for corpus-controlled strings elsewhere in this module.
    """
    lines = [
        f"{exc.code.value}: refused in strict trust mode.",
        "",
        exc.advice,
        "",
        f"  tenant             {terminal_safe(exc.tenant_id) or '-'}",
        f"  generation         {terminal_safe(exc.generation_id) or '-'}",
        f"  calibration status {terminal_safe(exc.calibration_status) or '-'}",
    ]
    if exc.calibration_id:
        lines.append(f"  calibration        {terminal_safe(exc.calibration_id)}")
    lines += [
        "",
        # Named as an INSPECTION mode with its cost stated, never as the fix. A relaxed gate has
        # no failure mode once it is unnecessary -- it stops erroring and quietly stamps
        # `degraded` on answers that had earned `trusted` -- so an error message that recommends
        # it without saying what it costs is how a workaround outlives the problem it solved.
        "To look at results while you finish setting up, RECALL_TRUST_MODE=development retrieves",
        "and marks every result degraded with no certified threshold behind it. It is for",
        "inspection, not for serving. Every code above is explained in",
        CALIBRATION_DOC_URL,
    ]
    return "\n".join(lines)

def _search_scope(args: argparse.Namespace) -> Scope | None:
    """`--folder` / `--facet` as a `Scope`, or None when neither was given.

    `getattr` rather than direct access: this helper is reached from more than one parser, and a
    parser that has not declared the flags should search the whole corpus rather than raise.
    None, not `Scope()`, so an unscoped search takes the identical path it took before scoping
    existed instead of one that merely renders to the same SQL.
    """
    folder = getattr(args, "folder", None)
    facet = getattr(args, "facet", None)
    if folder is None and facet is None:
        return None
    return Scope(folder=folder, facet=facet)

def _lite_search_environment(store: object) -> dict[str, str] | None:
    """The process environment with the store's per-tenant rescue mode applied."""
    tenant = getattr(store, "tenant", None)
    if not isinstance(tenant, str):
        return None
    import os

    from recall._env import tenant_retrieval_environment

    return tenant_retrieval_environment(os.environ, tenant)

def _cmd_search(args: argparse.Namespace) -> None:
    # First, before any model or database work: a configuration that still asks for the removed
    # entailment judge is refused rather than served the wider, unjudged results.
    _refuse_removed_entailment()
    sqlite_snapshot = getattr(args, "sqlite_snapshot", None)
    if sqlite_snapshot is not None and args.locale:
        raise SystemExit("recall search: --sqlite-snapshot requires the canonical output; omit --locale")
    route = _runtime_route(args)
    if (refusal := route.table_refusal(args.table, "recall search")) is not None:
        raise SystemExit(refusal)
    # Before the embedder and the store: an empty `--folder "$DIR"` is a typing mistake, and it
    # must not cost a model load or a connection before it is reported (CCA BUG-010).
    try:
        scope = _search_scope(args)
    except ValueError as exc:
        raise SystemExit(f"recall search: {exc}") from exc
    # Also before the embedder: the MCP server refuses a bad judge or dates setting at startup, and the
    # CLI must refuse it as a message before a model load, not as a traceback after the search.
    try:
        judge = resolve_answerability_judge(os.environ)
        mode = answerability_mode(os.environ)
        relative_dates_enabled(os.environ)
    except ValueError as exc:
        raise SystemExit(f"recall search: {exc}") from exc
    embedder = _make_embedder(_lite_read_embedder(args, "search"))
    # ⚠️ Deliberately NOT `load_for(embedder.name)`, and a bug audit talked me into that once.
    #
    # `trusted_search` only consults the generation-bound resolver when `calibration is None`
    # (recall/trust.py). Passing a legacy artifact sets calibration_status="legacy_unbound",
    # which the strict policy maps to CALIBRATION_UNCERTIFIED, so pre-loading it REFUSES
    # searches on a deployment that has a properly certified, generation-bound calibration.
    # recall/trust.py states the rule directly: legacy JSON "is deliberately never auto-loaded:
    # it has no tenant, generation, pipeline, corpus, or labelled query-set binding".
    #
    # 🔑 The open consequence, which is a DESIGN question and not an oversight: the artifact
    # `recall calibrate` writes is therefore not read back by this path. Resolve that by
    # deciding where install-time calibration binds, not by reinstating the line below.
    calibration = None
    if (refusal := lite_route_refusal(args.dsn, route)) is not None:
        raise SystemExit(refusal)
    with _search_store(args, route, embedder.dim) as store:
        store.check_schema()
        policy, search_calibration = _cli_trust(embedder, calibration)
        source_security_policy = load_source_policy()
        source_access_context = (
            access_context_from_environment(args.tenant, purpose="retrieval")
            if source_security_policy is not None
            else None
        )
        if not may_leave_host(source_security_policy, source_access_context):
            judge = None
        # RECALL_DECISION_LEDGER=1 appends this decision (or its refusal) to the tenant's
        # audit table. Off unless the operator asked; a malformed value warns and stays off.
        from recall.decision_ledger import DecisionLedger

        # Caught at the call, not around the whole command: a refusal from `trusted_search` is a
        # policy decision with a rendered form, while an exception from the printing below would
        # be a real bug and must keep its traceback.
        try:
            result = trusted_search(
                store,
                embedder,
                args.query,
                # `-k` has no lower bound and `trusted_search`
                # refuses k < 1 as its FIRST statement, so `-k 0` tracebacked out of the
                # library before any of this command's own guards were reached. Clamped at
                # the source; the clamp in `_print_evidence` stays as defence in depth.
                k=max(1, args.k),
                scope=scope,
                calibration=search_calibration,
                policy=policy,
                security_policy=source_security_policy,
                access_context=source_access_context,
                document_expansion=(
                    DocumentExpansionPolicy(enabled=True) if args.expand_documents else None
                ),
                ledger=DecisionLedger.from_env(store, actor="cli"),
                # The tenant's rescue mode as the lite builder resolves it (`recall.lite.atomic`),
                # so a write and a search agree on whether an artifact is needed.
                env=_lite_search_environment(store),
            )
        except TrustRefusal as exc:
            print(refusal_message(exc), file=sys.stderr)
            raise SystemExit(EXIT_REFUSED) from exc
        if mode != "annotate":
            result = admitted(result, max(1, args.k), judge, veto=mode == "gate")
        if sqlite_snapshot is not None:
            snapshot_abstained = _print_evidence(
                result, max_items=args.k, document_mode=args.expand_documents,
                sqlite_snapshot=sqlite_snapshot, judge=judge,
            )
            _exit_for(snapshot_abstained, result.decision_state)
            return
        _print_search_listing(args, route, result, judge)

def _search_store(args: argparse.Namespace, route: RuntimeRoute, dim: int) -> PgVectorStore:
    """The store `recall search` reads: the generation route's, or the legacy table's."""
    if route.uses_generation:
        from recall.generation_store import GenerationStore

        return GenerationStore(args.dsn, dim, tenant=args.tenant)
    return open_legacy_store(args.dsn, dim=dim, table=args.table, tenant=args.tenant)

def _print_search_listing(
    args: argparse.Namespace, route: RuntimeRoute, result: TrustedResult, judge: Transport | None
) -> None:
    """Print the judged search listing, record its delivery, and exit by its decision."""
    # The listing's verdict covers what a retrieval bundle of `-k` cites; `--evidence` prints
    # that same bundle, except in document mode, which selects other passages and is judged
    # again on them.
    result = judged(result, max(1, args.k), judge)
    print(f"  route: {route.describe()}")
    _print_result(result)
    if delivery_logging_enabled():
        record_delivery(
            surface="cli_search", query=result.query, tenant=result.tenant_id or args.tenant,
            candidates=result.hits, rank_cut=result.diagnostics.rank_cut_ids,
            delivered=[delivered_hit(hit) for hit in result.hits], reasons={}, otherwise="not_delivered",
            abstained=result.abstained, trust_state=result.trust_state,
        )
    if args.locale:
        _print_localized_result(result, args.locale)
    if args.evidence:
        _print_evidence(
            result,
            max_items=args.k,
            document_mode=args.expand_documents,
            judge=judge if args.expand_documents else None,
        )
    _exit_for(result.abstained, result.decision_state)

def _exit_for(abstained: bool, decision_state: str | None) -> None:
    """Map an abstention, and a question set aside as out of scope, to their distinct exit statuses."""
    if decision_state == "out_of_scope":
        raise SystemExit(EXIT_OUT_OF_SCOPE)
    if abstained:
        raise SystemExit(EXIT_ABSTAINED)



def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_search(sub)
