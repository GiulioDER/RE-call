"""`recall graph`: inspect or rebuild the derived semantic evidence graph.

On PostgreSQL the graph belongs to a generation (`recall.generations`). On a lite store it belongs
to the file's one corpus (`recall.lite.graph`). An optional `--generation` on Lite status or rebuild
must name that corpus. Compile accepts `--generation` on PostgreSQL only.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

from recall.hidden_sources import including_hidden
from recall.lite import is_lite_dsn, lite_dsn_path

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

    from recall.index_graph import GraphReadiness
    from recall.types import Chunk


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "graph", help="inspect or rebuild the derived semantic evidence graph"
    )
    parser.set_defaults(_opens_db=True, func=_cmd_graph)
    graph_sub = parser.add_subparsers(dest="graph_cmd", required=True)
    rebuild = graph_sub.add_parser(
        "rebuild", help="rebuild deterministic graph rows for an existing generation"
    )
    rebuild.add_argument(
        "--generation", help="the generation to rebuild: required on PostgreSQL; a lite store's own corpus by default"
    )
    status = graph_sub.add_parser("status", help="show the graph build marker and its recorded counts")
    status.add_argument("--generation", help="the generation to report: the active one by default")
    compile_ = graph_sub.add_parser(
        "compile",
        help="build the opt-in LLM-compiled graph (RECALL_COMPILED_GRAPH_*) for the corpus in force",
    )
    compile_.add_argument("--generation", help="PostgreSQL: the generation to compile, the active one by default")
    compile_.add_argument(
        "--force", action="store_true", help="clear the backoff a credit or provider stop set, and build"
    )
    compile_.add_argument(
        "--retry-rejected",
        action="store_true",
        help="also send again the sources whose refusal is cached (each is paid for again)",
    )
    compile_.add_argument(
        "--dry-run",
        action="store_true",
        help="print the reserved cost of one attempt per uncached source, and the cap; send nothing",
    )


def _cmd_graph(args: argparse.Namespace) -> None:
    from recall.runtime_route import generations_table_refusal

    # A lite store refuses another table itself (`lite_read_meta`).
    if not is_lite_dsn(args.dsn) and (
        refusal := generations_table_refusal(getattr(args, "table", None), "recall graph")
    ) is not None:
        raise SystemExit(refusal)
    if args.graph_cmd == "compile":
        _compile(args)
        return
    if is_lite_dsn(args.dsn):
        readiness = _lite_graph(args)
    elif args.graph_cmd == "rebuild":
        from recall.generations import GenerationManager

        if not args.generation:
            raise SystemExit("recall graph rebuild: --generation is required on PostgreSQL")
        readiness = GenerationManager(args.dsn, args.tenant).rebuild_graph(args.generation)
    else:
        from recall.generation_store import GenerationStore
        from recall.generation_types import NoActiveGeneration

        # Reads the readiness marker only, so the width is a placeholder.
        store = GenerationStore(args.dsn, 1, tenant=args.tenant)
        try:
            readiness = store.graph_readiness(args.generation)
        except NoActiveGeneration as exc:  # a message, not a traceback (CCA BUG-005)
            raise SystemExit(f"recall graph status: {exc}; pass --generation to read another") from exc
        finally:
            store.close()
    print(json.dumps(readiness.__dict__, indent=2, default=str))


def _require_lite_graph_target(args: argparse.Namespace) -> dict[str, str]:
    from recall.cli_commands._lite import lite_read_meta
    from recall.trust import terminal_safe

    command = f"recall graph {args.graph_cmd}"
    meta = lite_read_meta(command, args)
    if meta is None:
        raise SystemExit(f"{command}: no lite store at {lite_dsn_path(args.dsn)}; `recall index <memory folder>` creates it")
    if meta.get("tenant") != args.tenant:
        held = terminal_safe(meta.get("tenant"))
        raise SystemExit(f"{command}: {lite_dsn_path(args.dsn)} holds tenant {held!r}; pass --tenant {held} to read it")
    return meta


def _lite_graph(args: argparse.Namespace) -> GraphReadiness:
    from recall.backends import write_session
    from recall.lite import LiteStore
    from recall.trust import terminal_safe

    command = f"recall graph {args.graph_cmd}"
    meta = _require_lite_graph_target(args)

    def refuse_another(current: str) -> None:
        if args.generation and args.generation != current:
            raise SystemExit(
                f"{command}: a lite store has one corpus, {terminal_safe(current)}; --generation {terminal_safe(args.generation)} is not it"
            )

    if args.graph_cmd == "status":
        from recall.lite.graph import read_marker, readiness
        from recall.lite.store import corpus_fingerprint_of, generation_id_for

        # A diagnostic must also work before graph tables exist, without creating them.
        with closing(sqlite3.connect(f"{lite_dsn_path(args.dsn).resolve().as_uri()}?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            if conn.execute("SELECT value FROM meta WHERE key = 'tenant'").fetchone() != (args.tenant,):
                raise SystemExit(f"{command}: the store tenant changed during inspection; retry")
            marker = read_marker(conn)
            generation = str(marker["generation_id"]) if marker is not None else generation_id_for(
                corpus_fingerprint_of(conn.execute("SELECT id, text, embedding FROM chunks"))
            )
            result = readiness(marker, args.tenant, generation)
            refuse_another(result.generation_id)
            return result

    # `lite_read_meta` has refused a table other than the file's one.
    with LiteStore.from_dsn(args.dsn, dim=int(meta["dim"]), tenant=args.tenant) as store:
        # Hash before the lane so an unchanged corpus is a cache hit under it (CCA PERF-001).
        store.lite_generation_id()
        with write_session(store, "graph rebuild"):
            refuse_another(store.lite_generation_id())
            graph = store.rebuild_semantic_graph()
            refuse_another(graph.generation_id)
            with store.snapshot():
                result = store.graph_readiness()
                if result != graph.readiness():
                    raise SystemExit(f"{command}: the corpus changed during the graph rebuild; retry")
            return result


def _iter_lite_compile_chunks(args: argparse.Namespace) -> Generator[Chunk, None, None]:
    from recall.lite.store_schema import SCHEMA_VERSION
    from recall.types import Chunk

    path = lite_dsn_path(args.dsn).resolve()
    if not path.exists():
        raise ValueError(f"no lite store at {path}; `recall index <memory folder>` creates it")
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            meta = dict(conn.execute("SELECT key, value FROM meta"))
            if meta.get("tenant") != args.tenant:
                raise ValueError("the lite store does not hold the requested tenant")
            if meta.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"unsupported Lite store schema version, expected {SCHEMA_VERSION}")
            width = meta.get("dim", "")
            if not (isinstance(width, str) and width.isascii() and width.isdecimal() and width[0] != "0"):
                raise ValueError("invalid Lite store embedding width")
            for cid, source, text, stored_metadata in conn.execute(
                "SELECT id, source, text, metadata FROM chunks ORDER BY id"
            ):
                metadata = json.loads(stored_metadata)
                if not isinstance(metadata, dict):
                    raise ValueError("the Lite chunk metadata must be a JSON object")
                yield Chunk(id=cid, source=source, text=text, metadata=metadata)
    except sqlite3.Error as exc:
        raise ValueError(f"cannot read the Lite store ({type(exc).__name__})") from None


@including_hidden()
def _compile_estimate(args: argparse.Namespace, env: Mapping[str, str]) -> None:
    from recall.compiled_graph.artifact import CompiledGraphArtifactError
    from recall.compiled_graph.service import estimate_compile

    try:
        if is_lite_dsn(args.dsn):
            with closing(_iter_lite_compile_chunks(args)) as chunks:
                print(estimate_compile(args.tenant, chunks, env, retry_rejected=args.retry_rejected))
            return

        from recall.generation_store import GenerationStore

        with closing(GenerationStore(args.dsn, 1, tenant=args.tenant)) as store:
            store.set_fixed_generation(args.generation or store.active_generation_id())
            print(estimate_compile(args.tenant, store.iter_chunks(), env, retry_rejected=args.retry_rejected))
    except (CompiledGraphArtifactError, ValueError) as exc:
        raise SystemExit(f"recall graph compile: {exc}") from None


def _compile(args: argparse.Namespace) -> None:
    import os

    from recall.cli_commands._shared import _make_embedder
    from recall.compiled_graph.provider import CompiledGraphConfigError
    from recall.compiled_graph.service import (
        MODE_BY_TENANT_ENV,
        MODE_ENV,
        ROOT_ENV,
        active_binding,
        artifact_root,
        compiled_graph_mode,
        ensure_for_store,
    )

    env = dict(os.environ)
    try:
        mode, root = compiled_graph_mode(env, args.tenant), artifact_root(env)
    except (CompiledGraphConfigError, ValueError) as exc:
        raise SystemExit(f"recall graph compile: {exc}") from None
    if mode == "off":
        raise SystemExit(
            f"recall graph compile: the compiled graph is off for tenant {args.tenant!r}; set "
            f"{MODE_ENV} (or {MODE_BY_TENANT_ENV}) to shadow or active"
        )
    if root is None:
        raise SystemExit(f"recall graph compile: {ROOT_ENV} is not set, so there is nowhere to build")
    lite = is_lite_dsn(args.dsn)
    if lite and args.generation is not None:
        raise SystemExit("recall graph compile: --generation is only supported on PostgreSQL")
    lite_meta = _require_lite_graph_target(args) if lite else None
    if args.dry_run:
        _compile_estimate(args, env)
        return
    if lite_meta is not None:
        from recall.backends import write_session
        from recall.cli_commands._shared import _require_lite_read_profile, _typed_and_shell_embedder
        from recall.embedding_core import profile_lineage_mismatch
        from recall.lite import LiteStore
        from recall.lite.refresh import embedder_refusal

        _require_lite_read_profile(lite_meta.get("embedder_profile"), lite_dsn_path(args.dsn), "graph compile")
        typed, shell = _typed_and_shell_embedder(args)
        recorded = lite_meta.get("embedder_spec")
        spec = typed or shell or recorded or str(args.embedder)
        if recorded and spec != recorded:
            selector = "--embedder" if typed else "RECALL_EMBEDDER"
            raise SystemExit(
                f"recall graph compile: {selector}={spec!r} differs from the store's embedder "
                f"{recorded!r}. Remove the override or use the recorded embedder"
            )
        embedder = _make_embedder(spec)
        settings = {**env, "RECALL_EMBEDDER": spec}
        with LiteStore.from_dsn(args.dsn, dim=embedder.dim, tenant=args.tenant) as store:
            # The write lane, so a forget cannot run while this build reads the corpus.
            with write_session(store, "graph compile"):
                refusal = embedder_refusal(store, embedder, settings) or profile_lineage_mismatch(
                    embedder, settings.get("RECALL_EMBED_PROFILE", "").strip()
                )
                if refusal is not None:
                    raise SystemExit(f"recall graph compile: {refusal}")
                message = ensure_for_store(
                    store, embedder, env, force=args.force, retry_rejected=args.retry_rejected
                )
    else:
        from recall.generation_store import GenerationStore

        embedder = _make_embedder(args.embedder)
        generations = GenerationStore(args.dsn, embedder.dim, tenant=args.tenant)
        try:
            serving = active_binding(generations)
            generations.set_fixed_generation(args.generation or generations.active_generation_id())
            message = ensure_for_store(
                generations, embedder, env, force=args.force, retry_rejected=args.retry_rejected,
                serving_binding=serving,
            )
        finally:
            generations.close()
    print(message)
    if message.startswith("compiled graph not built"):
        raise SystemExit(1)
