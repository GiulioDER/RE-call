"""`recall reasoning`: opt-in reasoning projection, proposals, query, trace and audit tools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from recall.store import PgVectorStore

from recall.cli_commands._shared import _cli_trust, _make_embedder
from recall.runtime_route import RouteConfigurationError, RuntimeRoute, resolve_runtime_route
from recall.security_policy import access_context_from_environment, load_source_policy

if TYPE_CHECKING:
    from recall.calibration import Calibration
    from recall.embeddings import Embedder
    from recall.reasoning import ReasoningResponse
    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.trust_policy import TrustPolicy


def _add_graph_expansion_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--graph-expansion",
        choices=["auto", "off", "one-hop"],
        default="auto",
        help="global one-hop graph expansion, or an explicit off or one-hop override",
    )


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_reasoning = sub.add_parser(
        "reasoning",
        help="explicit opt-in reasoning projection, proposals, query, trace and audit tools",
    )
    p_reasoning.set_defaults(_opens_db=True, func=_cmd_reasoning)
    reasoning_sub = p_reasoning.add_subparsers(dest="reasoning_cmd", required=True)
    p_reasoning_projection = reasoning_sub.add_parser(
        "projection", help="build and inspect the derived reasoning projection"
    )
    p_reasoning_projection.add_argument(
        "--include-text",
        action="store_true",
        help="include evidence text in the projection summary input. Defaults off for privacy.",
    )
    p_reasoning_proposals = reasoning_sub.add_parser(
        "proposals", help="inspect deterministic inference proposals"
    )
    p_reasoning_proposals.add_argument(
        "--include-extracted",
        action="store_true",
        help="ask for proposals replayed from prose extraction. Always refuses: no extraction "
        "record is persisted where the query path can read it.",
    )
    p_reasoning_query = reasoning_sub.add_parser("query", help="run a bounded reasoning query")
    p_reasoning_query.add_argument("query")
    p_reasoning_query.add_argument("-k", type=int, default=5)
    p_reasoning_query.add_argument("--source")
    p_reasoning_query.add_argument(
        "--mode",
        choices=["evidence_assembly", "proposal_assisted", "review_required", "retrieval_only"],
        default="proposal_assisted",
    )
    p_reasoning_query.add_argument("--max-steps", type=int, default=None)
    p_reasoning_query.add_argument("--max-graph-nodes", type=int, default=None)
    p_reasoning_query.add_argument("--max-graph-entities", type=int, default=None)
    p_reasoning_query.add_argument("--max-evidence-tokens", type=int, default=2048)
    _add_graph_expansion_argument(p_reasoning_query)
    p_reasoning_trace = reasoning_sub.add_parser(
        "trace", help="run a bounded query and export only the reasoning trace"
    )
    p_reasoning_trace.add_argument("query")
    p_reasoning_trace.add_argument("--output", required=True)
    p_reasoning_trace.add_argument("-k", type=int, default=5)
    p_reasoning_trace.add_argument("--source")
    p_reasoning_trace.add_argument("--max-steps", type=int, default=None)
    p_reasoning_trace.add_argument("--max-graph-nodes", type=int, default=None)
    p_reasoning_trace.add_argument("--max-graph-entities", type=int, default=None)
    p_reasoning_trace.add_argument("--max-evidence-tokens", type=int, default=2048)
    _add_graph_expansion_argument(p_reasoning_trace)
    p_reasoning_audit = reasoning_sub.add_parser(
        "audit", help="run the reasoning integration audit"
    )
    p_reasoning_audit.add_argument("--query", default="reasoning audit sentinel")


def _refuse_untrusted_reasoning_inspection(trust_state: str, policy: "TrustPolicy") -> None:
    if trust_state != "trusted" and policy.strict:
        raise SystemExit(
            "reasoning inspection refused in strict mode: generation identity or calibration is "
            "missing. Set RECALL_TRUST_MODE=development to inspect degraded artifacts."
        )


def _reasoning_trace_export(response: "ReasoningResponse") -> dict[str, object]:
    trace = response.to_dict()["reasoning_trace"]
    if trace is None:
        reason = (
            response.refusal_reason or response.trusted_evidence.failure_code or response.outcome
        )
        raise SystemExit(f"reasoning trace unavailable: {reason}")
    assert isinstance(trace, dict)
    initial = trace.get("initial_retrieval")
    if isinstance(initial, dict):
        initial.pop("reason", None)
    return trace


def _reasoning_query_or_trace(
    args: argparse.Namespace,
    store: PgVectorStore,
    embedder: "Embedder",
    policy: "TrustPolicy",
    calibration: "Calibration | None",
    security_policy: "SourceSecurityPolicy | None",
    access_context: "AccessContext | None",
) -> None:
    """`recall reasoning query` prints the response; `trace` writes only its reasoning trace."""
    from recall.answer_provider import resolve_answer_profile, resolve_answer_provider
    from recall_mcp.reasoning_api import reasoning_query

    # Resolved here as well as in `recall_mcp/server.py`, because a facility reachable
    # from exactly one of two front doors is the defect this whole change exists to
    # remove: anyone verifying the wiring the obvious way, from the CLI, would read
    # `no_answer_provider` and conclude the integration does not work. `trace` shares
    # this call on purpose, so an exported trace describes the same run `query` makes.
    # `audit` deliberately does NOT, matching the MCP server: it reports what the
    # deterministic layer refuses and must not spend a model call to do it.
    try:
        answer_provider = resolve_answer_provider()
        answer_profile = resolve_answer_profile()
    except ValueError as exc:
        # One line and exit 2, matching `--include-extracted` in `_cmd_reasoning` and every other
        # refusal in this CLI. Left raw, a typo in RECALL_REASONING_ANSWER_* would
        # hand the operator a traceback through the whole resolver, which is the
        # opposite of what those carefully variable-naming messages are FOR.
        print(f"recall reasoning: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    response = reasoning_query(
        store,
        embedder,
        args.query,
        source=args.source,
        k=args.k,
        mode=getattr(args, "mode", "proposal_assisted"),
        max_steps=args.max_steps,
        max_graph_nodes=args.max_graph_nodes,
        max_graph_entities=args.max_graph_entities,
        max_evidence_tokens=args.max_evidence_tokens,
        graph_expansion=args.graph_expansion.replace("-", "_"),
        answer_provider=answer_provider,
        answer_profile=answer_profile,
        policy=policy,
        calibration=calibration,
        security_policy=security_policy,
        access_context=access_context,
    )
    if args.reasoning_cmd == "trace":
        payload = _reasoning_trace_export(response)
        Path(args.output).write_text(
            json.dumps(payload, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"trace: {args.output}")
        return
    print(json.dumps(response.to_dict(), indent=2, default=str))


def _cmd_reasoning(args: argparse.Namespace) -> None:
    # Legacy process-global calibration is deliberately never auto-loaded here. See the longer
    # note in `_cmd_search` (recall/cli_commands/search_cmd.py), kept beside the search path
    # where the design question originated.
    calibration = None

    try:
        route = _runtime_route(args)
    except RouteConfigurationError as exc:
        raise SystemExit(f"recall reasoning: {exc}") from exc
    if (refusal := route.table_refusal(args.table, "recall reasoning")) is not None:
        raise SystemExit(refusal)
    embedder = _make_embedder(args.embedder)
    from recall.generation_store import GenerationStore
    from recall_mcp.graph_projection import reasoning_projection
    from recall_mcp.reasoning_admin import reasoning_proposals
    from recall_mcp.reasoning_api import reasoning_audit

    if route.uses_generation:
        reasoning_store_context: PgVectorStore = GenerationStore(
            args.dsn, embedder.dim, tenant=args.tenant
        )
    else:
        reasoning_store_context = PgVectorStore(
            args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant
        )
    with reasoning_store_context as store:
        store.check_schema()
        _reasoning_policy, _reasoning_calibration = _cli_trust(embedder, calibration)
        source_security_policy = load_source_policy()
        source_access_context = (
            access_context_from_environment(args.tenant, purpose="retrieval")
            if source_security_policy is not None
            else None
        )
        if args.reasoning_cmd == "projection":
            projection = reasoning_projection(
                store,
                include_text=args.include_text,
                security_policy=source_security_policy,
                access_context=source_access_context,
            )
            _refuse_untrusted_reasoning_inspection(projection.trust_state, _reasoning_policy)
            print(projection.model_dump_json(indent=2))
            return
        if args.reasoning_cmd == "proposals":
            try:
                proposal_result = reasoning_proposals(
                    store,
                    include_extracted=args.include_extracted,
                    security_policy=source_security_policy,
                    access_context=source_access_context,
                )
            except ValueError as exc:
                # `--include-extracted` always refuses. Left raw it was the flag's only
                # reachable outcome AND a traceback, where every
                # neighbouring refusal in this CLI prints one line and exits 2.
                print(f"recall reasoning: {exc}", file=sys.stderr)
                raise SystemExit(2) from exc
            trust_state = (
                "trusted" if proposal_result.generation_id != "legacy" else "degraded"
            )
            _refuse_untrusted_reasoning_inspection(trust_state, _reasoning_policy)
            print(proposal_result.model_dump_json(indent=2))
            return

        if args.reasoning_cmd in {"query", "trace"}:
            _reasoning_query_or_trace(
                args, store, embedder, _reasoning_policy, _reasoning_calibration,
                source_security_policy, source_access_context,
            )
            return
        if args.reasoning_cmd == "audit":
            print(
                reasoning_audit(
                    store,
                    embedder,
                    query=args.query,
                    policy=_reasoning_policy,
                    calibration=_reasoning_calibration,
                    security_policy=source_security_policy,
                    access_context=source_access_context,
                ).model_dump_json(indent=2)
            )
            return
        raise SystemExit(f"unknown reasoning subcommand: {args.reasoning_cmd}")
def _runtime_route(args: argparse.Namespace) -> RuntimeRoute:
    route = getattr(args, "_runtime_route", None)
    return route if route is not None else resolve_runtime_route()
