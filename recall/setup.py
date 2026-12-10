from __future__ import annotations

import getpass
import os
import shutil
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from typing import Callable, Literal, Mapping, Sequence

# OpenRouter's OpenAI compatible endpoint, one the reasoning arm can be pointed at. The base URL
# is the only record of which provider was chosen: `_host_of` in the truth extraction engine
# already turns it into an audit identity, so a separate provider name would be a second source
# of truth for the same fact.
from recall.answer_provider import OPENROUTER_BASE_URL
from recall.claude_code import (
    PLUGIN_INSTALL_LINES,
    claude_code_detected,
    install_hooks,
    install_user_skills,
    plugin_skill_sources,
    register_mcp_server,
    user_skill_dir,
)
from recall.codex import codex_code_detected, install_codex_integration
from recall import setup_choices
from recall.embedding_providers.local import default_fastembed_cache_dir
from recall.seed import SeedPlan, plan_seed, seed_corpus
from recall.setup_choices import (
    LOCAL_PROVIDER as LOCAL_PROVIDER,
    MANUAL_MODEL as MANUAL_MODEL,
    MODEL_DOWNLOAD_FLOOR_BYTES as MODEL_DOWNLOAD_FLOOR_BYTES,
    OPENAI_BASE_URL as OPENAI_BASE_URL,
    Choice as Choice,
    HardwareProbe as HardwareProbe,
    embedder_choices as embedder_choices,
    reasoning_model_choices as reasoning_model_choices,
    reasoning_provider_choices as reasoning_provider_choices,
    reranker_choices as reranker_choices,
)
from recall.store import DEFAULT_TABLE
from recall.setup_files import (  # re-exported: moved verbatim, same objects
    CLAUDE_MD_BEGIN as CLAUDE_MD_BEGIN,
    CLAUDE_MD_END as CLAUDE_MD_END,
    CalibrationResult as CalibrationResult,
    DEFAULT_CALIBRATION_PATH as DEFAULT_CALIBRATION_PATH,
    DEFAULT_CLAUDE_MD_PATH as DEFAULT_CLAUDE_MD_PATH,
    SETUP_BEGIN as SETUP_BEGIN,
    SETUP_END as SETUP_END,
    _claude_md_block as _claude_md_block,
    _looks_like_windows_path as _looks_like_windows_path,
    _memory_md_starter as _memory_md_starter,
    _quote_env as _quote_env,
    _refuse_removed_entailment_in as _refuse_removed_entailment_in,
    _removed_entailment_problem as _removed_entailment_problem,
    _require_local_output_path as _require_local_output_path,
    _require_local_path as _require_local_path,
    _resolve_output_path as _resolve_output_path,
    _update_env_block as _update_env_block,
    _update_markdown_block as _update_markdown_block,
    calibrate_from_files as calibrate_from_files,
    scaffold_claude_md as scaffold_claude_md,
    scaffold_memory_index as scaffold_memory_index,
)
from recall.memory_index import (  # noqa: F401  # re-exported: public names of this module
    DEFAULT_MEMORY_DIR,
    _safe_error,
    index_memory_directory,
)

DEFAULT_ENV_PATH = Path(".env")

#: Ollama's OpenAI compatible endpoint, offered as the default for a local server.
LOCAL_BASE_URL_DEFAULT = "http://localhost:11434/v1"

#: A local server ignores the key, and the OpenAI client refuses an empty one. Deliberately not
#: the same string as `LOCAL_PROVIDER`: the two mean different things (which provider was chosen,
#: versus the placeholder credential sent to it), and a shared literal would let a mixup between
#: the two call sites pass every test silently.
LOCAL_API_KEY = "unused-local-key"

#: The `.env` keys the registered MCP server also needs. The server never reads `.env`, so each
#: of these is copied into its registration as well; left only in `.env`, reranking and the
#: reasoning arm never ran there and a cloud embedder had no key (issues 1393, 1394).
#: The trust mode both registered servers start under. A corpus setup has just built is
#: uncalibrated, which a strict server refuses with `INDEX_NOT_READY`; the Claude Code server
#: always got this, while the Codex server got none and so ran strict (issue 1427).
SETUP_TRUST_MODE = "development"

SERVER_SETTING_KEYS = (
    "RECALL_RERANK",
    "RECALL_RERANK_MODEL",
    "RECALL_RERANK_REVISION",
    "RECALL_REASONING_EXPANSION",
    "RECALL_REASONING_EXPANSION_MODEL",
    "RECALL_REASONING_EXPANSION_BASE_URL",
    "RECALL_REASONING_EXPANSION_API_KEY",
    "VOYAGE_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
)



def _server_settings(values: Mapping[str, str]) -> dict[str, str]:
    """The `SERVER_SETTING_KEYS` values to hand a registered server, Claude Code's or Codex's.

    Empty values are left out. RECALL_RERANK=0 is left out too, because an explicit
    RECALL_RERANK=0 conflicts with a RECALL_RETRIEVAL_PROFILE the client exports. A declined
    reasoning arm is passed as RECALL_REASONING_EXPANSION=0: nothing conflicts with it, and the
    client lays the registration over its own environment, so left out, an inherited
    RECALL_REASONING_EXPANSION=1 would turn on the paid arm the user declined (CCA ENV-001).

    A local reranker also gets RECALL_SEARCH_CONCURRENCY=1. RECALL_RERANK=1 runs the legacy
    profile, which has no latency budget and admits four searches at once, each a cross-encoder
    predict on every core, in every stdio server a client opens (CCA PERF-002, owner decision
    2026-11-19). One at a time bounds that; the queue still holds the others.
    """
    settings = {
        "RECALL_ENV": "development",
        "RECALL_INDEX_MODE": "legacy",
        "RECALL_EMBED_PROFILE": "",
    }
    settings.update({
        key: values[key]
        for key in SERVER_SETTING_KEYS
        if values.get(key) not in (None, "")
        and not (key == "RECALL_RERANK" and values[key] == "0")
    })
    if settings.get("RECALL_RERANK") == "1":
        settings["RECALL_SEARCH_CONCURRENCY"] = "1"
    return settings


def _retrieval_profile_warning(
    settings: Mapping[str, str], environ: Mapping[str, str]
) -> str | None:
    """What an exported RECALL_RETRIEVAL_PROFILE will do to the server setup registers, or None.

    The client lays the registration over its own environment, so a profile it exports meets the
    reranker setup chose. RECALL_RETRIEVAL_PROFILE=fast with RECALL_RERANK=1 makes the server
    refuse to start, which a client shows only as a server with no tools (CCA DEPLOY-003, owner
    decision 2026-11-19: warn at setup). Setup can see only its own shell, so the warning says
    that the client's environment is what decides. The check is the server's own startup check,
    which also refuses `quality` without its pinned artifact and `code` without coreb-code.
    """
    exported = environ.get("RECALL_RETRIEVAL_PROFILE", "").strip()
    if not exported or settings.get("RECALL_RERANK") != "1":
        return None
    from recall.profiles import resolve_retrieval_profile
    from recall_mcp.retrieval import startup_retrieval_profile

    try:
        startup_retrieval_profile(dict({**environ, **settings}))
    except ValueError as exc:
        return (
            f"Warning: this shell exports RECALL_RETRIEVAL_PROFILE={exported}. If the client that "
            f"starts the registered server exports it too, that server will refuse to start ({exc}). "
            "Unset it in that client, or set what this message names."
        )
    without_cap = {k: v for k, v in settings.items() if k != "RECALL_SEARCH_CONCURRENCY"}
    try:
        own = resolve_retrieval_profile({**environ, **without_cap}).max_concurrency
    except ValueError:
        # A malformed RECALL_SEARCH_CONCURRENCY in this shell: the registration's value wins on
        # the server, so there is nothing to say, and setup must not fail over a note.
        return None
    if own > 1 and settings.get("RECALL_SEARCH_CONCURRENCY") == "1":
        return (
            f"Note: this shell exports RECALL_RETRIEVAL_PROFILE={exported}. The registered server "
            f"runs the reranker one search at a time (RECALL_SEARCH_CONCURRENCY=1), not the {own} "
            "that profile allows, so under its latency budget a waiting search may be shed."
        )
    return None


def _probe_gpu() -> str | None:
    try:
        import torch
    except Exception:  # BROAD-CATCH: fail-open
        torch = None
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return str(torch.cuda.get_device_name(0))
        except Exception:  # BROAD-CATCH: fail-open
            pass
        try:
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "apple mps"
        except Exception:  # BROAD-CATCH: fail-open
            pass
    if shutil.which("nvidia-smi"):
        return "nvidia-smi"
    return None


def _probe_internet(url: str = "https://pypi.org", timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout):  # noqa: S310 - install-time probe
            return True
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def probe_hardware(path: Path | None = None) -> HardwareProbe:
    root = path or Path.cwd()
    free_bytes = shutil.disk_usage(root).free
    fastembed_available = setup_choices.module_available("fastembed")
    fastembed_free_bytes = None
    if fastembed_available:
        try:
            cache = (default_fastembed_cache_dir() or Path(gettempdir())).resolve()
            while not cache.exists() and cache != cache.parent:
                cache = cache.parent
            fastembed_free_bytes = shutil.disk_usage(cache).free
        except (OSError, RuntimeError):
            fastembed_free_bytes = 0
    return HardwareProbe(
        cpu_count=os.cpu_count(),
        gpu=_probe_gpu(),
        free_bytes=free_bytes,
        internet=_probe_internet(),
        fastembed_available=fastembed_available,
        sentence_transformers_available=setup_choices.module_available("sentence_transformers"),
        total_ram_bytes=_probe_total_ram(),
        fastembed_free_bytes=fastembed_free_bytes,
    )


def _probe_total_ram() -> int | None:
    """Total physical memory, `None` when it cannot be read. Never raises.

    Imported at call time because `recall.wizard.probe` imports this module.
    """
    try:
        from recall.wizard.probe import probe_ram

        return probe_ram()[0]
    except Exception:  # BROAD-CATCH: fail-open
        return None


def _schema_dim_conflict(dsn: str, expected_dim: int, table: str | None = None) -> str | None:
    """The library's own incompatibility message if `table` disagrees on width, else None.

    Asks `check_schema` rather than reading `pg_attribute` here, so there is one authority on
    what "compatible" means and this cannot drift from it.

    `table` matters: the wizard must check the table the caller actually uses. Checking a
    hard-coded `chunks` would report a conflict against a leftover table a `--table` user does
    not care about, and stay silent about the one they do.

    Only `SchemaIncompatible` is a conflict. Every other failure returns None on purpose: no
    database yet, no table yet, no psycopg, no permission, and migrations pending, none of which
    mean the width is wrong, and the wizard has always been runnable before a schema exists.
    A table that is behind on migrations has an unknown width rather than a wrong one, so it is
    not grounds for refusing a choice.
    """
    try:
        from recall.schema import SchemaIncompatible
        from recall.store import DEFAULT_TABLE, PgVectorStore
    except Exception:  # BROAD-CATCH: fail-open
        return None
    try:
        with PgVectorStore(dsn, dim=expected_dim, table=table or DEFAULT_TABLE) as store:
            store.check_schema()
    except SchemaIncompatible as exc:
        return str(exc)
    except Exception:  # BROAD-CATCH: fail-open
        return None
    return None


def _schema_prepare_state(
    dsn: str,
    expected_dim: int,
    table: str | None = None,
) -> tuple[Literal["compatible", "needs_apply", "conflict", "grants_required", "unknown"], str | None]:
    """Classify what setup needs to do before this embedder can be used."""
    try:
        from psycopg.errors import InsufficientPrivilege

        from recall.schema import SchemaIncompatible, SchemaTooOld, _connect, check_schema
        from recall.store import DEFAULT_TABLE
    except Exception:  # BROAD-CATCH: fail-open
        return "unknown", None
    try:
        with _connect(dsn) as conn:
            check_schema(conn, table=table or DEFAULT_TABLE, dim=expected_dim)
    except SchemaTooOld as exc:
        return "needs_apply", str(exc)
    except SchemaIncompatible as exc:
        return "conflict", str(exc)
    except InsufficientPrivilege:
        return "grants_required", None
    except Exception:  # BROAD-CATCH: fail-open
        return "unknown", None
    return "compatible", None


def _schema_database_target(dsn: str) -> tuple[str, int, str]:
    from ipaddress import ip_address

    from recall.dsn_security import _connection_parameters

    parameters = _connection_parameters(dsn)
    if parameters.get("service") or any(
        option in parameters and not parameters[option]
        for option in ("host", "hostaddr", "port", "dbname")
    ):
        raise ValueError
    host = parameters.get("host", "")
    address = parameters.get("hostaddr", "")
    port = parameters.get("port", "5432")
    database = parameters.get("dbname") or parameters.get("user")
    if not database or any("," in field for field in (host, address, port)):
        raise ValueError
    destination = address or host
    if destination and not destination.startswith(("/", "@")):
        try:
            destination = str(ip_address(destination))
        except ValueError:
            destination = destination.lower()
    return destination, int(port), database


def _schema_serving_grants_error(table: str) -> SystemExit:
    return SystemExit(
        f"The serving role lacks required schema access for {table!r}. "
        "Generate the SQL with 'recall schema grants --role <serving-role>' using the same "
        "--table option, apply it as the object owner, and rerun setup."
    )


def _require_schema_serving_access(dsn: str, table: str) -> None:
    from psycopg import Error
    from psycopg.errors import InsufficientPrivilege

    from recall.schema import (
        IDEMPOTENCY_RECEIPT_TABLES,
        LEDGER_TABLE,
        SUPERSESSION_REVISION_TABLES,
        _connect,
    )
    from recall.store import SPARSE_TABLE

    try:
        with _connect(dsn) as conn:
            row = conn.execute(
                "SELECT bool_and(COALESCE(has_table_privilege(to_regclass(name), privilege), false)) "
                "FROM (VALUES (%s::text[], ARRAY['SELECT']), "
                "             (%s, ARRAY['SELECT', 'INSERT', 'UPDATE', 'DELETE']), "
                "             (%s, ARRAY['SELECT', 'INSERT', 'DELETE']), "
                "             (%s, ARRAY['SELECT', 'INSERT', 'UPDATE'])) AS required(names, privileges) "
                "CROSS JOIN LATERAL unnest(names) AS relations(name) "
                "CROSS JOIN LATERAL unnest(privileges) AS checked(privilege)",
                (
                    [LEDGER_TABLE],
                    [table, SPARSE_TABLE],
                    list(IDEMPOTENCY_RECEIPT_TABLES),
                    list(SUPERSESSION_REVISION_TABLES),
                ),
            ).fetchone()
    except InsufficientPrivilege:
        raise _schema_serving_grants_error(table) from None
    except Error as exc:
        raise SystemExit(
            "The wizard could not verify schema access using the serving connection. "
            f"Original error: {_safe_error(exc, dsn)}"
        ) from exc
    if not row or not row[0]:
        raise _schema_serving_grants_error(table)


def _prepare_schema_for_embedder(
    *,
    dsn: str,
    migration_dsn: str | None,
    table: str | None,
    embedder: Choice,
    print_fn: Callable[..., None],
) -> None:
    """Make the selected embedder usable now, or stop with a message the user can act on."""
    if embedder.dim is None:
        return
    from recall.schema import apply_migrations
    from recall.store import DEFAULT_TABLE

    ddl_dsn = migration_dsn or dsn
    state, detail = _schema_prepare_state(dsn, embedder.dim, table)
    target_table = table or DEFAULT_TABLE

    if state == "grants_required":
        raise _schema_serving_grants_error(target_table)
    if state == "compatible":
        if ddl_dsn != dsn:
            _require_schema_serving_access(dsn, target_table)
        return
    if state == "needs_apply":
        if ddl_dsn != dsn:
            from psycopg import OperationalError, ProgrammingError

            try:
                serving_target = _schema_database_target(dsn)
                migration_target = _schema_database_target(ddl_dsn)
            except (LookupError, OperationalError, ProgrammingError, ValueError):
                raise SystemExit(
                    "The wizard could not verify the serving and migration database targets. "
                    "Specify a single database target in each DSN without a PostgreSQL service."
                ) from None
            if serving_target != migration_target:
                raise SystemExit(
                    "The serving DSN and --migration-dsn must identify the same PostgreSQL database."
                )
        if detail:
            print_fn(detail)
        try:
            applied = apply_migrations(ddl_dsn, table=target_table, dim=embedder.dim)
        except Exception as exc:  # BROAD-CATCH: error-translation
            raise SystemExit(
                "The wizard could not prepare the schema automatically. Pass --migration-dsn if "
                "the serving DSN is read only, and verify that the chosen role can create tables "
                f"and indexes. Original error: {_safe_error(exc, ddl_dsn)}"
            ) from exc
        if ddl_dsn != dsn:
            _require_schema_serving_access(dsn, target_table)
            serving_state, _ = _schema_prepare_state(dsn, embedder.dim, target_table)
            if serving_state == "grants_required":
                raise _schema_serving_grants_error(target_table)
            if serving_state != "compatible":
                raise SystemExit(
                    f"The serving schema for {target_table!r} is not compatible after migration. "
                    "Check that both connections resolve the same schema and rerun setup."
                )
        if applied:
            print_fn(f"Prepared {target_table!r} for {embedder.dim} dimensions.")
        else:
            print_fn(f"Verified {target_table!r} for {embedder.dim} dimensions.")
        return
    if state == "unknown":
        print_fn(
            f"The database could not be reached, so the schema for {target_table!r} was not "
            "prepared. Apply it by hand with 'recall schema apply' once the database is "
            "reachable, then rerun setup or index/search directly."
        )
        return

    if detail:
        print_fn(detail)
    # A count cannot authorize DROP: concurrent writes and FORCE RLS can make
    # populated tables appear empty, and replacement also discards serving grants.
    raise SystemExit(
        f"The selected embedder needs vector({embedder.dim}), but the existing schema for "
        f"{target_table!r} is incompatible. The wizard will not rebuild existing tables "
        "automatically. Use an embedder matching the existing schema, or point setup at a "
        "fresh table name or database."
    )


def probe_reasoning_model(
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 20.0,
) -> str | None:
    """Send one minimal completion. `None` when it worked, otherwise what went wrong.

    A wrong key, a retired model id and a local server that is not running are the three likely
    failures, and each is far cheaper to find here than on the reader's first reasoning query.

    This never raises. It runs against three different providers and a base URL the user typed,
    so the set of reachable exception types is not knowable from here, and letting one escape
    would turn an optional step into a failed install. The caller prints the string and writes
    the configuration regardless.

    The call runs on a daemon thread joined with `timeout`, rather than relying on the client's
    own `timeout` alone. httpx treats a bare float as separate connect, read, write and pool
    timeouts, and its read timeout only bounds the gap between chunks of a streamed response, not
    the total call. A slow endpoint that trickles bytes could otherwise keep resetting that timer
    forever. The thread is a daemon so a call that never returns cannot block interpreter exit.
    """
    if not setup_choices.module_available("openai"):
        return 'the openai package is not installed, install "recall-rag[extract]"'

    outcome: str | None = f"no response within {timeout:.0f}s"

    def call() -> None:
        nonlocal outcome
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,
            )
            # No token cap is sent. `max_tokens` is rejected outright by OpenAI's o series and by
            # GPT-5, which want `max_completion_tokens`, so capping here would report a working
            # model as unreachable. Those models are not in the menu but manual entry can name
            # one, and a probe that cries failure over a working configuration is worse than no
            # probe at all. The prompt asks for a single short word instead, so a compliant model
            # answers briefly by construction and generation cost stays bounded without a cap
            # that would misreport a working o series or GPT-5 model as unreachable.
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with a single short word."}],
            )
            outcome = None
        except Exception as exc:  # BROAD-CATCH: fail-open
            outcome = type(exc).__name__

    try:
        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        thread.join(timeout)
    except Exception as exc:  # BROAD-CATCH: fail-open
        # Starting or joining the thread is outside `call`'s own try/except, so a failure here
        # (an OS refusing a new thread is the realistic case) needs its own net. The never raise
        # rule covers this path too, not just what happens inside the call itself.
        return type(exc).__name__
    return outcome


def _prompt_twice(
    input_fn: Callable[[str], str],
    print_fn: Callable[..., None],
    text: str,
    *,
    secret: bool = False,
) -> str:
    """Ask, and on a blank answer ask once more. Empty when both answers are blank.

    A stray Enter should not cost the reader the whole wizard, and giving up after the second
    blank stops a scripted or piped stdin from looping forever. Three call sites need a non blank
    answer and share this so the retry rule lives in exactly one place: the local endpoint's
    model id prompt, the manual model id prompt, and the cloud provider's API key prompt.
    """
    answer = _prompt(input_fn, print_fn, text, secret=secret)
    if answer:
        return answer
    print_fn("That was blank. One more try:")
    return _prompt(input_fn, print_fn, text, secret=secret)


def _looks_locally_hosted(base_url: str) -> bool:
    """Whether `base_url`'s host is obviously on this machine, not a completeness check.

    A model server on a private LAN or behind an internal DNS name is a legitimate local setup
    this cannot recognize, so this is used only to decide whether to print a warning, never to
    refuse a value. The three names checked are the ones a reader would actually type.
    """
    try:
        host = (urllib.parse.urlsplit(base_url).hostname or "").lower()
    except ValueError:
        # `urlsplit` raises on a malformed IPv6 literal, an unclosed bracket being the easy typo.
        # This decides whether to PRINT A WARNING on a value the reader typed, so raising here
        # would end the interview over a typo and lose every answer already given. A URL that
        # cannot be parsed is certainly not recognisably local, so the warning is the right
        # outcome and returning False produces it.
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


def _reasoning_interview(
    input_fn: Callable[[str], str],
    print_fn: Callable[..., None],
    probe: HardwareProbe,
    *,
    security_required: bool,
    cloud_keys: dict[str, str],
) -> dict[str, str]:
    """Ask yes or no, then provider, then model. Returns the keys to write.

    Always returns `RECALL_REASONING`, so that switched off and never configured stay
    distinguishable in the file. `cloud_keys` may gain a provider key the user supplies here,
    which is why it is taken as a mutable dict rather than a mapping.
    """
    off = {"RECALL_REASONING_EXPANSION": "0"}
    if not _ask_yes_no(
        input_fn, print_fn, "Enable the optional reasoning arm?", default=False
    ):
        return off
    if not setup_choices.module_available("openai"):
        print_fn('Reasoning arm skipped. Install the SDK with pip install "recall-rag[openai]".')
        return off

    provider = _choose(
        input_fn,
        print_fn,
        "Choose the provider for the reasoning arm:",
        reasoning_provider_choices(probe, security_required=security_required),
        sole_note=(
            "Reasoning provider: local endpoint, the only option while data security is "
            "required. Cloud providers stay withheld until that answer changes."
        ),
    )

    if provider.value == LOCAL_PROVIDER:
        base_url = (
            _prompt(
                input_fn,
                print_fn,
                f"Base URL for the local endpoint [{LOCAL_BASE_URL_DEFAULT}]: ",
            )
            or LOCAL_BASE_URL_DEFAULT
        )
        if security_required and not _looks_locally_hosted(base_url):
            print_fn(
                "Warning: answering yes to the security question withheld the cloud "
                f"providers, but {base_url!r} does not look like a local address. This "
                "endpoint will receive the query and the retrieved evidence."
            )
        api_key = LOCAL_API_KEY
        model = _prompt_twice(input_fn, print_fn, "Model id: ")
    else:
        base_url = provider.value
        key_name = (
            "OPENROUTER_API_KEY" if base_url == OPENROUTER_BASE_URL else "OPENAI_API_KEY"
        )
        api_key = cloud_keys.get(key_name, "")
        if not api_key:
            api_key = _prompt_twice(input_fn, print_fn, f"{key_name}: ", secret=True)
            if not api_key:
                print_fn("Reasoning arm skipped: no API key was given.")
                return off
            cloud_keys[key_name] = api_key
        model_choice = _choose(
            input_fn,
            print_fn,
            "Choose the model for the reasoning arm:",
            reasoning_model_choices(base_url),
        )
        model = model_choice.value
        if model == MANUAL_MODEL:
            model = _prompt_twice(input_fn, print_fn, "Model id: ")

    if not model:
        print_fn("Reasoning arm skipped: no model id was given.")
        return off

    failure = probe_reasoning_model(base_url=base_url, api_key=api_key, model=model)
    if failure is None:
        print_fn(f"Reasoning arm verified against {model}.")
    else:
        print_fn(f"Could not reach {model}: {failure}")
        print_fn("Writing the settings anyway. Correct them in .env and try again.")

    return {
        "RECALL_REASONING_EXPANSION": "1",
        "RECALL_REASONING_EXPANSION_MODEL": model,
        "RECALL_REASONING_EXPANSION_BASE_URL": base_url,
        "RECALL_REASONING_EXPANSION_API_KEY": api_key,
    }


def _prompt(
    input_fn: Callable[[str], str],
    print_fn: Callable[..., None],
    text: str,
    *,
    secret: bool = False,
) -> str:
    if secret and input_fn is input and sys.stdin is not None and sys.stdin.isatty():
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                return getpass.getpass(text).strip()
            except getpass.GetPassWarning:
                raise RuntimeError("The terminal could not disable echo for credential input.") from None
    print_fn(text, end="")
    return input_fn("").strip()


def _ask_yes_no(
    input_fn: Callable[[str], str],
    print_fn: Callable[..., None],
    text: str,
    *,
    default: bool | None = None,
) -> bool:
    suffix = " [y/n] "
    if default is True:
        suffix = " [Y/n] "
    elif default is False:
        suffix = " [y/N] "
    while True:
        raw = _prompt(input_fn, print_fn, f"{text}{suffix}").lower()
        if not raw and default is not None:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print_fn("Please answer yes or no.")


def _choose(
    input_fn: Callable[[str], str],
    print_fn: Callable[..., None],
    title: str,
    choices: Sequence[Choice],
    *,
    sole_note: str | None = None,
    ask_again_when_unavailable: bool = False,
) -> Choice:
    """The option the reader picks, never one this machine cannot run.

    Picking an unavailable option normally keeps `choices[0]`, the runnable baseline: for a
    reranker that baseline is "off", which is a sound default. For the
    embedder it is `hashing`, which retrieves far worse than the model the reader was reaching
    for, so that call site passes `ask_again_when_unavailable` and the menu asks again instead.
    """
    if not choices:
        raise ValueError(f"no choices available for {title}")
    if not choices[0].available:
        # The fallback below returns choices[0] when someone picks an option this machine cannot
        # run, so the first entry has to be the runnable baseline. Every builder puts it there.
        # Failing here is far better than the alternative, which is writing an unrunnable value
        # into .env under a message announcing it was kept for safety.
        raise ValueError(f"the first choice for {title} must be runnable")
    if len(choices) == 1 and sole_note is not None:
        # A menu of one is not a choice. The hardware probe already decided this, so asking the
        # reader to type `1` costs a keystroke and tells them nothing. Say what was selected and
        # why nothing else was offered. Only call sites that pass a note opt into this, so
        # nothing else in the wizard changes shape without saying so.
        print_fn(sole_note)
        return choices[0]
    print_fn(title)
    for i, choice in enumerate(choices, 1):
        suffix = "" if choice.available else f"  ({choice.unavailable_tag})"
        print_fn(f"  {i}. {choice.label}: {choice.description}{suffix}")
    while True:
        raw = _prompt(input_fn, print_fn, "Select a number: ")
        try:
            idx = int(raw)
        except ValueError:
            idx = 0
        if 1 <= idx <= len(choices):
            picked = choices[idx - 1]
            if picked.available:
                return picked
            # Unavailable options are offered so the reader can see the feature exists and ask
            # for it. The choice still cannot be written to .env: the module is absent or the
            # machine cannot hold the model, so it would fail at index or query time, long after
            # the person who could fix it walked away.
            # Falling back to choices[0] relies on the first entry being the always-runnable
            # baseline, which `reranker_choices` guarantees.
            print_fn(picked.unavailable_note)
            if ask_again_when_unavailable:
                print_fn("Choose another option.")
                continue
            print_fn(f"Keeping {choices[0].label} for now.")
            return choices[0]
        print_fn(f"Choose one of 1..{len(choices)}.")


@dataclass(frozen=True)
class _ClientAnswers:
    """What the interview decided about wiring Claude Code and Codex, after the MCP check."""

    claude_detected: bool
    claude_wiring: bool
    codex_wiring: bool
    write_time: bool
    prompt_time: bool
    skill_sources: dict[str, Path]
    skill_copy: bool


def run_setup_wizard(
    *,
    dsn: str,
    migration_dsn: str | None = None,
    table: str | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
    claude_md_path: Path = DEFAULT_CLAUDE_MD_PATH,
    memory_dir: Path = DEFAULT_MEMORY_DIR,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
) -> dict[str, str]:
    _refuse_removed_entailment_in(env_path)
    probe = _report_hardware(print_fn)
    security_required = _ask_yes_no(
        input_fn, print_fn, "Is data security necessary for this installation?", default=True
    )
    cloud_keys = {} if security_required else _ask_cloud_keys(input_fn, print_fn)
    embedder = _choose_embedder(
        input_fn,
        print_fn,
        probe,
        security_required=security_required,
        cloud_keys=cloud_keys,
        dsn=dsn,
        migration_dsn=migration_dsn,
        table=table,
    )
    reranker = _choose(
        input_fn,
        print_fn,
        "Choose whether to enable reranking:",
        reranker_choices(probe, security_required=security_required),
    )
    reasoning_values = _reasoning_interview(
        input_fn,
        print_fn,
        probe,
        security_required=security_required,
        cloud_keys=cloud_keys,
    )
    scaffold_requested = _ask_yes_no(
        input_fn,
        print_fn,
        "Scaffold CLAUDE.md and a memory/ directory for this project?",
        default=True,
    )
    project_root = Path.cwd().resolve()
    seed_plan = plan_seed(project_root)
    seed_requested = _ask_seed(input_fn, print_fn, seed_plan)
    clients = _ask_client_wiring(input_fn, print_fn)

    # Every step that can download a model or open a connection runs after `.env` is written:
    # run before, an interruption during a long model download loses the whole completed
    # interview, not just that step.
    values = _env_values(dsn, embedder, reranker, reasoning_values, cloud_keys)
    _write_env(env_path, values, security_required=security_required, print_fn=print_fn)
    if clients.claude_wiring or clients.codex_wiring:
        warning = _retrieval_profile_warning(_server_settings(values), os.environ)
        if warning:
            print_fn(warning)
    if scaffold_requested:
        _run_scaffold(
            claude_md_path=claude_md_path,
            memory_dir=memory_dir,
            dsn=dsn,
            embedder=embedder,
            table=table,
            cloud_keys=cloud_keys,
            print_fn=print_fn,
        )
    if seed_requested:
        _run_seed(
            dsn=dsn,
            embedder=embedder,
            plan=seed_plan,
            table=table,
            cloud_keys=cloud_keys,
            print_fn=print_fn,
        )
    # Prompt-time search reads this folder, the one the scaffolded CLAUDE.md tells the agent to
    # write to, rather than the client's own project memory folder (#1426).
    memory_root = memory_dir if scaffold_requested else None
    if clients.claude_wiring:
        _run_claude_wiring(
            dsn=dsn,
            embedder=embedder,
            table=table,
            values=values,
            clients=clients,
            project_root=project_root,
            memory_root=memory_root,
            print_fn=print_fn,
        )
    if clients.codex_wiring:
        _run_codex_wiring(
            dsn=dsn,
            embedder=embedder,
            table=table,
            values=values,
            clients=clients,
            project_root=project_root,
            memory_root=memory_root,
            print_fn=print_fn,
        )
    _run_plugin_step(clients, print_fn)
    return values


def _report_hardware(print_fn: Callable[..., None]) -> HardwareProbe:
    probe = probe_hardware()
    print_fn(
        "Hardware check: "
        f"cpu={probe.cpu_count or 'unknown'}, "
        f"gpu={probe.gpu or 'none'}, "
        f"free_disk={probe.free_bytes // (1024 * 1024 * 1024)} GB, "
        f"internet={'yes' if probe.internet else 'no'}"
    )
    return probe


def _ask_cloud_keys(
    input_fn: Callable[[str], str], print_fn: Callable[..., None]
) -> dict[str, str]:
    """The API keys given, blank answers left out. Asked only when data security is not required."""
    print_fn("Step 1b, optional API keys. Leave blank to skip.")
    cloud_keys: dict[str, str] = {}
    for key in ("VOYAGE_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        value = _prompt(input_fn, print_fn, f"{key}: ", secret=True)
        if value:
            cloud_keys[key] = value
    return cloud_keys


def _choose_embedder(
    input_fn: Callable[[str], str],
    print_fn: Callable[..., None],
    probe: HardwareProbe,
    *,
    security_required: bool,
    cloud_keys: dict[str, str],
    dsn: str,
    migration_dsn: str | None,
    table: str | None,
) -> Choice:
    """The embedder picked, with the schema made ready for its width before anything else is asked."""
    embedder = _choose(
        input_fn,
        print_fn,
        "Choose the embedder you want to use:",
        embedder_choices(probe, security_required=security_required, cloud_keys=cloud_keys),
        sole_note=(
            "Embedder: hashing, the only one this machine can use. It needs no download and "
            "no network, and it retrieves noticeably worse than a real model. Install one "
            'with pip install "recall-rag[fastembed]", or set an API key above, then rerun '
            "setup."
        ),
        ask_again_when_unavailable=True,
    )
    _prepare_schema_for_embedder(
        dsn=dsn,
        migration_dsn=migration_dsn,
        table=table,
        embedder=embedder,
        print_fn=print_fn,
    )
    return embedder


def _ask_seed(
    input_fn: Callable[[str], str], print_fn: Callable[..., None], seed_plan: SeedPlan
) -> bool:
    if seed_plan.is_empty:
        return False
    return _ask_yes_no(
        input_fn,
        print_fn,
        f"Seed the corpus now from this project ({seed_plan.describe()})?",
        default=True,
    )


def _ask_client_wiring(
    input_fn: Callable[[str], str], print_fn: Callable[..., None]
) -> _ClientAnswers:
    """Ask about each client detected, then drop both wirings when the mcp extra is missing."""
    claude_detected = claude_code_detected()
    claude_wiring = False
    codex_detected = codex_code_detected()
    codex_wiring = False
    write_time = True
    prompt_time = True
    if claude_detected:
        claude_wiring = _ask_yes_no(
            input_fn,
            print_fn,
            "Register the recall MCP server with Claude Code and install session hooks?",
            default=True,
        )
    if claude_wiring:
        write_time = _ask_yes_no(
            input_fn,
            print_fn,
            "Search memory on every write and inject what matches?\n"
            "  Adds about 1 second to each Write, Edit and Bash call, and roughly 1% to tokens.\n"
            "  Measured benefit: 6 task rescues against 1 regression, p = 0.125, not significant.",
            default=True,
        )
        prompt_time = _ask_yes_no(
            input_fn,
            print_fn,
            "Search project memory with each prompt, before Claude answers?\n"
            "  Adds about 0.4 seconds per turn and names up to three prior records; it reads\n"
            "  local memo files, so it needs no database and no network.\n"
            "  Benefit UNMEASURED: no A/B, unlike the hook above.",
            default=True,
        )
    if codex_detected:
        codex_wiring = _ask_yes_no(
            input_fn,
            print_fn,
            "Register the recall MCP server with Codex and install its plugin and session hooks?",
            default=True,
        )
    if (claude_wiring or codex_wiring) and not setup_choices.module_available("mcp"):
        print_fn('MCP registration skipped. Install "recall-rag[mcp]" and rerun setup to register.')
        claude_wiring = codex_wiring = False
    skill_sources = plugin_skill_sources() if claude_detected else {}
    skill_copy = False
    if skill_sources:
        listed = ", ".join(sorted(skill_sources))
        skill_copy = _ask_yes_no(
            input_fn,
            print_fn,
            f"Copy the {listed} skill(s) into {user_skill_dir()} for a user-level install?",
            default=False,
        )
    return _ClientAnswers(
        claude_detected=claude_detected,
        claude_wiring=claude_wiring,
        codex_wiring=codex_wiring,
        write_time=write_time,
        prompt_time=prompt_time,
        skill_sources=skill_sources,
        skill_copy=skill_copy,
    )


def _env_values(
    dsn: str,
    embedder: Choice,
    reranker: Choice,
    reasoning_values: Mapping[str, str],
    cloud_keys: Mapping[str, str],
) -> dict[str, str]:
    # The security answer is not saved: it only filtered the choices above, and nothing reads it
    # after setup (#1396). RECALL_SPARSE is not written either: nothing reads it (#1398).
    values: dict[str, str] = {
        "RECALL_DSN": dsn,
        "RECALL_EMBEDDER": embedder.value,
    }
    if reranker.value == "RECALL_RERANK=1":
        values["RECALL_RERANK"] = "1"
    elif reranker.value.startswith("RECALL_RERANK=1;"):
        values["RECALL_RERANK"] = "1"
        for chunk in reranker.value.split(";")[1:]:
            key, _, value = chunk.partition("=")
            if key and value:
                values[key] = value
    else:
        values["RECALL_RERANK"] = "0"

    values.update(reasoning_values)
    values.update(cloud_keys)
    return values


def _write_env(
    env_path: Path,
    values: dict[str, str],
    *,
    security_required: bool,
    print_fn: Callable[..., None],
) -> None:
    _update_env_block(env_path, values)
    print_fn(f"Wrote {env_path}")
    print_fn(
        f"Data security required: {'yes' if security_required else 'no'}. This answer applied "
        "to this setup run only: it chose which options were offered above. It is not saved, "
        "and nothing enforces it after setup."
    )
    # Setup no longer offers to calibrate (#1395): the file it fitted was never read by search,
    # which serves only a calibration published against a generation.
    print_fn(
        "Search threshold: not calibrated by setup. Run recall wizard to build, calibrate and "
        "publish a generation, which is the calibration search uses."
    )


def _run_scaffold(
    *,
    claude_md_path: Path,
    memory_dir: Path,
    dsn: str,
    embedder: Choice,
    table: str | None,
    cloud_keys: dict[str, str],
    print_fn: Callable[..., None],
) -> None:
    try:
        scaffold_claude_md(claude_md_path)
        print_fn(f"Updated {claude_md_path}")
        if scaffold_memory_index(memory_dir):
            print_fn(f"Wrote {memory_dir / 'MEMORY.md'}")
        else:
            print_fn(f"{memory_dir / 'MEMORY.md'} already exists, left unchanged.")
        index_memory_directory(
            dsn=dsn,
            embedder_name=embedder.value,
            memory_dir=memory_dir,
            table=table,
            env=cloud_keys,
            print_fn=print_fn,
        )
    except Exception as exc:  # BROAD-CATCH: fail-open
        print_fn(f"Could not scaffold CLAUDE.md/memory: {exc}")


def _run_seed(
    *,
    dsn: str,
    embedder: Choice,
    plan: SeedPlan,
    table: str | None,
    cloud_keys: dict[str, str],
    print_fn: Callable[..., None],
) -> None:
    try:
        seed_corpus(
            dsn=dsn,
            embedder_name=embedder.value,
            plan=plan,
            table=table,
            env=cloud_keys,
            print_fn=print_fn,
        )
    except Exception as exc:  # BROAD-CATCH: fail-open
        print_fn(f"Could not seed the corpus: {_safe_error(exc, dsn)}")


def _run_claude_wiring(
    *,
    dsn: str,
    embedder: Choice,
    table: str | None,
    values: Mapping[str, str],
    clients: _ClientAnswers,
    project_root: Path,
    memory_root: Path | None,
    print_fn: Callable[..., None],
) -> None:
    try:
        registration = register_mcp_server(
            dsn=dsn,
            embedder=embedder.value,
            table=table or DEFAULT_TABLE,
            trust_mode=SETUP_TRUST_MODE,
            settings=_server_settings(values),
            project_root=project_root,
            print_fn=print_fn,
        )
        if registration in ("skipped", "already-registered"):
            print_fn(
                "Claude Code wiring is incomplete because MCP registration was refused. "
                "Existing hooks were left unchanged."
            )
            return
        install_hooks(
            dsn=dsn,
            embedder=embedder.value,
            table=table or DEFAULT_TABLE,
            write_time=clients.write_time,
            prompt_time=clients.prompt_time,
            project_root=project_root,
            memory_root=memory_root,
            print_fn=print_fn,
        )
        print_fn(
            "Claude Code is wired up. The tools appear in the NEXT session, not this one."
        )
    except Exception as exc:  # BROAD-CATCH: fail-open
        print_fn(
            f"Could not wire up Claude Code: {_safe_error(exc, dsn)}\n"
            "Register it by hand with the block in docs/USING_WITH_CLAUDE.md."
        )


def _run_codex_wiring(
    *,
    dsn: str,
    embedder: Choice,
    table: str | None,
    values: Mapping[str, str],
    clients: _ClientAnswers,
    project_root: Path,
    memory_root: Path | None,
    print_fn: Callable[..., None],
) -> None:
    try:
        install_codex_integration(
            dsn=dsn,
            tenant="default",
            embedder=embedder.value,
            table=table or DEFAULT_TABLE,
            write_time=clients.write_time,
            prompt_time=clients.prompt_time,
            project_root=project_root,
            memory_root=memory_root,
            server_env={**_server_settings(values), "RECALL_TRUST_MODE": SETUP_TRUST_MODE},
            print_fn=print_fn,
        )
        print_fn(
            "Codex is wired up. Restart Codex so it refreshes the personal marketplace and "
            "loads the RE-call plugin."
        )
    except Exception as exc:  # BROAD-CATCH: fail-open
        print_fn(f"Could not wire up Codex: {_safe_error(exc, dsn)}")


def _run_plugin_step(clients: _ClientAnswers, print_fn: Callable[..., None]) -> None:
    if not clients.claude_detected:
        return
    skill_sources = clients.skill_sources
    print_fn(
        "The RE-call plugin for Claude Code bundles the MCP server, the session hooks and "
        f"the {', '.join(sorted(skill_sources))} skills. Install it from inside Claude Code "
        "with:"
    )
    for line in PLUGIN_INSTALL_LINES:
        print_fn(f"  {line}")
    if not skill_sources:
        print_fn(
            "The skills ship inside that plugin; installing it is how this install gets them."
        )
    elif clients.skill_copy:
        try:
            installed = install_user_skills(skill_sources, print_fn=print_fn)
            missing = sorted(set(skill_sources) - set(installed))
            if missing:
                print_fn(
                    f"Not installed: {', '.join(missing)}. Copy them into {user_skill_dir()} "
                    "by hand, or install the plugin with the lines above."
                )
        except Exception as exc:  # BROAD-CATCH: fail-open
            print_fn(
                f"Could not install the skills: {_safe_error(exc, str(user_skill_dir()))}\n"
                f"Copy them into {user_skill_dir()} by hand."
            )
