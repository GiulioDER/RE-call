from __future__ import annotations

from recall.cli_commands.policy import _refuse_under_source_policy

import argparse
from pathlib import Path
from recall.context import context_policy_for_profile
from recall.embeddings import embedding_profile_id
from recall.index import (
    Indexer,
    chunk_code,
)
from recall.store import DEFAULT_TABLE, PgVectorStore
from recall.cli_commands._shared import (
    _make_embedder,
    _refuse_removed_entailment,
    _run_queries,
    _runtime_route,
)

def register_demo_code(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sub.add_parser(
        "demo",
        help="index corpus/ and run sample memory queries",
        description=(
            "Index the relative path `corpus` and run sample queries against it. ⚠️ That path "
            "exists in a git clone and NOT in a `pip install`, so from an installed package this "
            "indexes an absent directory. It refuses the default table `chunks`, where real "
            "memory lives: pass --table with a scratch table. `recall quickstart` is the "
            "pip-install equivalent: it carries its corpus inside the wheel and provisions its "
            "own database."
        ),
    ).set_defaults(
        _opens_db=True, func=_cmd_demo
    )
    sub.add_parser(
        "code",
        help="index recall's own source and run sample code queries",
        description=(
            "Index recall's own Python source and run sample code-retrieval queries against "
            "it. Unlike `demo`, this resolves the installed package directory, so it works from a "
            "wheel as well as a clone. It writes to the fixed table `recall_code` and ignores "
            "--table. Useful for seeing what code chunking does before pointing `recall index "
            "--glob` at a repository of your own."
        ),
    ).set_defaults(_opens_db=True, func=_cmd_code)

def _cmd_demo(args: argparse.Namespace) -> None:
    # Checked first, as `search` does: a configuration that still asks for the removed
    # entailment judge is refused before the embedder loads a model or probes a provider.
    _refuse_removed_entailment()
    # The demo indexes, and prints names and previews of hits, without a source policy.
    _refuse_under_source_policy(
        "recall demo", "the demo indexes and prints hits without source authorization"
    )
    # `chunks` is where every real legacy corpus lives, so fictional demo documents (or whatever
    # folder named `corpus` sits in the cwd) indexed there would be retrieved beside real memory
    # (CCA STAKES-008). Refused rather than redirected: a scratch table is one flag away, and
    # `recall quickstart` already isolates its own corpus.
    # Compared case-folded: PostgreSQL folds an unquoted `Chunks` to the same table.
    if args.table.lower() == DEFAULT_TABLE:
        raise SystemExit(
            f"recall demo: refusing to index the demo corpus into {DEFAULT_TABLE!r}, the table "
            "real memory is kept in. Pass --table with a scratch table (prepared with "
            "`recall --table <name> schema apply`), or run `recall quickstart`, which keeps its "
            "corpus in a table and tenant of its own."
        )
    route = _runtime_route(args)
    embedder = _make_embedder(args.embedder)
    # Never auto-loaded; see the note beside `calibration = None` in `_cmd_search` above.
    calibration = None
    if route.uses_generation:
        raise SystemExit(f"{route.describe()}: the filesystem demo is unavailable")
    with PgVectorStore(
        args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant
    ) as store:
        store.check_schema()
        stats = Indexer(
            store,
            embedder,
            context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
        ).index_path("corpus")
        print(f"indexed {stats.chunks} chunks from {stats.files} files\n")
        _run_queries(
            store,
            embedder,
            [
                "what did we decide about caching?",
                "do we inject retrieved context into the prompt?",
                "how many requests per second can a client make?",
                # A deliberately unanswerable demo query. Its subject is chosen NOT to appear
                # in `recall/eval/offtopic_subjects.json`: a distinctive word from that pool,
                # written anywhere under `recall/`, disqualifies its subject for every code
                # corpus rooted at this repository. `tests/test_eval_synthetic.py` asserts it.
                "how do we handle llamas on mars?",
            ],
            calibration,
        )

def _cmd_code(args: argparse.Namespace) -> None:
    # Checked first, as in `_cmd_demo`.
    _refuse_removed_entailment()
    _refuse_under_source_policy(
        "recall code", "it indexes and prints hits without source authorization"
    )
    route = _runtime_route(args)
    embedder = _make_embedder(args.embedder)
    # Never auto-loaded; see the note beside `calibration = None` in `_cmd_search` above.
    calibration = None
    if route.uses_generation:
        raise SystemExit(f"{route.describe()}: local source indexing is unavailable")
    # index recall's own package source (content-agnostic engine, code-aware chunking)
    src = Path(__file__).resolve().parents[1]
    with PgVectorStore(
        args.dsn, dim=embedder.dim, table="recall_code", tenant=args.tenant
    ) as store:
        store.check_schema()
        stats = Indexer(
            store,
            embedder,
            chunker=chunk_code,
            context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
        ).index_path(src, glob="**/*.py")
        print(f"indexed {stats.chunks} code chunks from {stats.files} files\n")
        _run_queries(
            store,
            embedder,
            [
                "where is reciprocal rank fusion implemented?",
                "how are embeddings stored in postgres?",
                "how does cross-encoder reranking reorder hits?",
            ],
            calibration,
        )



def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    register_demo_code(sub)
