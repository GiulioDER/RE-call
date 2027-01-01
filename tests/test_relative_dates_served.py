"""The dates behind relative words reach every reader of a hit, beside its text, only when asked for.

Red proofs: `red_proofs.toml#relative-dates-adapter-embeds`,
`red_proofs.toml#relative-dates-always-on`,
`red_proofs.toml#relative-dates-cli-evidence-null`,
`red_proofs.toml#relative-dates-cli-misspelt`,
`red_proofs.toml#relative-dates-evidence-item`,
`red_proofs.toml#relative-dates-generation-unchecked`,
`red_proofs.toml#relative-dates-hit`,
`red_proofs.toml#relative-dates-index-unchecked`,
`red_proofs.toml#relative-dates-misspelt`,
`red_proofs.toml#relative-dates-null-in-answers`,
`red_proofs.toml#relative-dates-prompt-null`,
`red_proofs.toml#relative-dates-query-aware`,
`red_proofs.toml#relative-dates-reasoning-lost`,
`red_proofs.toml#relative-dates-reasoning-null`,
`red_proofs.toml#relative-dates-related`,
`red_proofs.toml#relative-dates-server-empty`,
`red_proofs.toml#relative-dates-server-misspelt`,
`red_proofs.toml#relative-dates-snapshot-base`,
`red_proofs.toml#relative-dates-snapshot-unshifted`.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from recall.application.retrieval import evidence_memory, search_memory
from recall.calibration import Calibration
from recall.cli_commands import search_cmd
from recall.cli_commands._shared import _print_result
from recall.cli_commands.search_cmd import _print_evidence
from recall.embeddings import HashingEmbedder
from recall.evidence import (
    EvidencePolicy,
    build_evidence_bundle,
    build_query_aware_evidence_bundle,
    render_compact_evidence_prompt,
    render_evidence_prompt,
)
from recall.index import Indexer
from recall.integrations import RELATIVE_DATES_KEY, default_evidence_policy, embedding_excluded_keys, trust_metadata
from recall.lite.store import LiteStore
from recall.reasoning import reasoning_response_from_dict
from recall.relative_dates import RELATIVE_DATES_ENV, SAID_AT_KEY, relative_dates_enabled
from recall.sqlite_rules import verify_sqlite_rules
from recall.trust_policy import TrustPolicy
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity
from recall_mcp.related_api import related_memory
from recall_mcp.settings import _validate_runtime_options
from tests.conftest import requires_db
from tests.test_answerability import _cli_args
from tests.test_generations import (  # noqa: F401  # `manager` is a fixture, used by name
    manager,
)
from tests.test_reasoning_api import _answered_payload
from tests.test_rule_scope_search import _generation_metadata
from tests.test_wizard_cca_hunt2_cli import _quiet_environment, _reached

DIM = 64
#: Low enough that every hit is admitted, so the evidence tools have something to return.
CALIBRATION = Calibration(embedder=f"hashing-{DIM}", threshold=0.01)
ON = {RELATIVE_DATES_ENV: "1"}
TEXT = "We repaired the harbour crane yesterday. We ordered a spare cable two weeks ago."
#: A code block longer than a piece, so its middle pieces hold no mark of it.
CUT_CODE = "```\n" + "\n\n".join(["echo rerun yesterday so skip"] * 80) + "\n```"
#: The words of someone else, which the memo's own `said_at` cannot date.
OTHER_MESSAGE = f"Begin forwarded message:\n\n{TEXT}"
QUESTION = "harbour crane repaired spare cable"
DATES = [("yesterday", "2023-05-09", None), ("two weeks ago", "2023-04-26", True)]


def _memo(said_at: str | None, body: str = TEXT) -> str:
    line = "" if said_at is None else f"{SAID_AT_KEY}: {said_at}\n"
    return f"---\ntype: note\n{line}---\n{body}\n"


def _phrases(dates: dict[str, Any] | None) -> list[tuple[str, str | None, bool | None]]:
    """The phrases of a `dates` field, none when it is missing, so a test fails on its assertion."""
    entries = [] if dates is None else dates["phrases"]
    return [(entry["words"], entry.get("date"), entry.get("approximate")) for entry in entries]


def _indexed(store: Any, folder: Path, said_at: str | None, body: str = TEXT) -> Any:
    folder.mkdir(exist_ok=True)
    (folder / "crane.md").write_text(_memo(said_at, body), encoding="utf-8", newline="\n")
    (folder / "other.md").write_text("The harbour office opens at nine.\n", encoding="utf-8", newline="\n")
    Indexer(store, HashingEmbedder(dim=DIM)).index_path(folder)
    return store


@pytest.fixture(params=["lite", pytest.param("postgres", marks=requires_db)])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    if request.param == "postgres":
        yield request.getfixturevalue("make_store")(DIM)
        return
    with LiteStore(tmp_path / "store" / "memory.db", dim=DIM) as opened:
        yield opened


def _served(reader: Callable[..., Any], store: Any, env: dict[str, str]) -> dict[str, Any]:
    result = reader(
        store, HashingEmbedder(dim=DIM), QUESTION, calibration=CALIBRATION, policy=TrustPolicy.development(), env=env
    )
    return json.loads(result.model_dump_json())


def test_search_and_evidence_give_the_dates_on_both_stores(store: Any, tmp_path: Path) -> None:
    _indexed(store, tmp_path / "mem", "2023-05-10")

    [hit] = [hit for hit in _served(search_memory, store, ON)["hits"] if hit["source"].endswith("crane.md")]
    assert _phrases(hit.get("dates")) == DATES
    assert hit["dates"]["said_at"] == "2023-05-10"
    assert hit["text"] == TEXT

    evidence = _served(evidence_memory, store, ON)
    [item] = [item for item in evidence["items"] if item["source"].endswith("crane.md")]
    assert _phrases(item.get("dates")) == DATES
    assert item["text"] == TEXT
    assert '"date":"2023-05-09"' in evidence["user_message"]


def test_nothing_else_in_the_answers_changes(store: Any, tmp_path: Path) -> None:
    _indexed(store, tmp_path / "mem", "2023-05-10")
    for reader, rows in ((search_memory, "hits"), (evidence_memory, "items")):
        off, on = _served(reader, store, {}), _served(reader, store, ON)
        assert off[rows] and not any("dates" in row for row in off[rows])
        assert any(row.pop("dates", None) for row in on[rows])
        # A timing differs between any two calls; the message holds the dates, asserted above.
        off, on = (
            {key: value for key, value in answer.items() if not key.endswith("_ms") and key != "user_message"}
            for answer in (off, on)
        )
        assert on == off


def test_a_memo_without_said_at_gets_no_dates(store: Any, tmp_path: Path) -> None:
    _indexed(store, tmp_path / "mem", None)
    assert not any("dates" in hit for hit in _served(search_memory, store, ON)["hits"])


@pytest.mark.parametrize(
    ("said_at", "body"),
    [
        pytest.param("last week", TEXT, id="no-day"),
        pytest.param("2023-05-10", OTHER_MESSAGE, id="other-message"),
    ],
)
def test_an_unusable_said_at_is_not_stored(
    store: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture, said_at: str, body: str
) -> None:
    with caplog.at_level(logging.WARNING, logger="recall.relative_dates"):
        _indexed(store, tmp_path / "mem", said_at, body)
    assert not any(SAID_AT_KEY in chunk.metadata for chunk in store.iter_chunks())
    assert ["crane.md" in record.getMessage() for record in caplog.records if record.name == "recall.relative_dates"] == [
        True
    ]


@requires_db
@pytest.mark.parametrize(
    ("said_at", "body", "stored"),
    [
        pytest.param("2023-05-10", TEXT, {"2023-05-10"}, id="usable"),
        pytest.param("last week", TEXT, {None}, id="no-day"),
        pytest.param("2023-05-10", OTHER_MESSAGE, {None}, id="other-message"),
    ],
)
def test_a_generation_stores_only_a_usable_said_at(
    manager: Any, said_at: str, body: str, stored: set[str | None]  # noqa: F811  # the imported fixture
) -> None:
    chunks = _generation_metadata(manager, _memo(said_at, body))
    assert {metadata.get(SAID_AT_KEY) for metadata in chunks} == stored


def test_the_pieces_of_a_cut_code_block_are_indexed_without_said_at(store: Any, tmp_path: Path) -> None:
    """`red_proofs.toml#relative-dates-cut-piece-index`."""
    folder = tmp_path / "mem"
    folder.mkdir()
    (folder / "crane.md").write_text(_memo("2023-05-10", CUT_CODE), encoding="utf-8", newline="\n")
    Indexer(store, HashingEmbedder(dim=DIM)).index_path(folder)
    chunks = sorted(store.iter_chunks(), key=lambda chunk: chunk.metadata["ord"])
    assert len(chunks) > 3
    assert not any(SAID_AT_KEY in chunk.metadata for chunk in chunks[1:-1])


@requires_db
def test_a_generation_stores_the_pieces_of_a_cut_code_block_without_said_at(
    manager: Any,  # noqa: F811  # the imported fixture
) -> None:
    """`red_proofs.toml#relative-dates-cut-piece-generation`."""
    chunks = sorted(_generation_metadata(manager, _memo("2023-05-10", CUT_CODE)), key=lambda metadata: metadata["ord"])
    assert len(chunks) > 3
    assert not any(SAID_AT_KEY in metadata for metadata in chunks[1:-1])


def test_related_evidence_gives_the_dates(
    store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _indexed(store, tmp_path / "mem", "2023-05-10")
    paragraphs = "\n\n".join([TEXT, "x " * 390, "Ordered again last month."])
    (tmp_path / "mem" / "crane.md").write_text(_memo("2023-05-10", paragraphs), encoding="utf-8", newline="\n")
    Indexer(store, HashingEmbedder(dim=DIM)).index_path(tmp_path / "mem")
    seed = next(chunk.id for chunk in store.iter_chunks() if chunk.text == TEXT)

    def items() -> list[dict[str, Any]]:
        result = related_memory(store, seed, calibration=CALIBRATION, policy=TrustPolicy.development())
        return json.loads(result.model_dump_json())["items"]

    assert not any("dates" in item for item in items())
    monkeypatch.setenv(RELATIVE_DATES_ENV, "1")
    phrases = [entry for item in items() for entry in item.get("dates", {}).get("phrases", [])]
    assert [(entry["words"], entry["first_day"]) for entry in phrases] == [("last month", "2023-04-01")]


def _hit(chunk_id: str = "crane#0", text: str = TEXT) -> TrustedHit:
    return TrustedHit(
        chunk=Chunk(id=chunk_id, source="memory", text=text, metadata={SAID_AT_KEY: "2023-05-10", "ord": 0}),
        cosine=0.8,
        confidence=1.0,
        verdict="ok",
        provenance=Provenance(source="memory", file="crane.md", ord=0, indexed_at=None),
        validity=Validity(valid_from=None, valid_until=None, superseded_by=None),
    )


def _result(*hits: TrustedHit) -> TrustedResult:
    return TrustedResult(
        query=QUESTION,
        hits=list(hits),
        abstained=False,
        reason="",
        gap_warning=False,
        staleness=StalenessReport(stale=False, newest_indexed_at=None, age=None, max_age=timedelta(days=1)),
        calibration_id="cal_fixture",
        calibration_status="certified",
    )


class _Words:
    def count_tokens(self, text: str) -> int:
        return len(text.split('"'))


def test_the_prompts_hold_the_dates_only_when_the_policy_asks() -> None:
    result = _result(_hit())
    plain = build_evidence_bundle(result, EvidencePolicy())
    dated = build_evidence_bundle(result, EvidencePolicy(relative_dates=True))

    for render in (render_evidence_prompt, render_compact_evidence_prompt):
        assert "dates" not in render(plain)[1]
        assert '"date":"2023-05-09"' in render(dated)[1]


def test_the_query_aware_packet_prices_and_returns_the_dates() -> None:
    bundle, _ = build_query_aware_evidence_bundle(
        _result(_hit()), max_items=3, tokenizer=_Words(), neighbours=lambda anchor: (), relative_dates=True
    )
    assert [_phrases(item.dates) for item in bundle.items if item.dates] == [DATES]


def test_the_dates_still_point_at_their_words_after_a_snapshot_correction(tmp_path: Path) -> None:
    snapshot = tmp_path / "shipments.sqlite"
    with closing(sqlite3.connect(snapshot)) as conn:
        conn.execute("CREATE TABLE shipments (ship_date TEXT)")
        conn.execute("INSERT INTO shipments VALUES ('230509')")
        conn.commit()
    note = f"shipments.ship_date\nLoaded yesterday.\nFormat: YYYY-MM-DD\n{TEXT}"
    bundle = build_evidence_bundle(_result(_hit(text=note)), EvidencePolicy(relative_dates=True))
    before = deepcopy(bundle.items[0].dates)
    assert _phrases(before) == [DATES[0], *DATES]

    checked, [check] = verify_sqlite_rules(bundle, snapshot)

    assert check.status == "format_corrected"
    [item] = checked.items
    assert item.text == f"shipments.ship_date\nLoaded yesterday.\n\n{TEXT}"
    assert _phrases(item.dates) == _phrases(before)
    entries: Any = item.dates and item.dates["phrases"]
    assert [item.text[entry["start"]:entry["end"]] for entry in entries] == [entry["words"] for entry in entries]
    assert bundle.items[0].dates == before


def test_a_reasoning_response_holds_the_dates_only_when_there_are_some() -> None:
    payload = _answered_payload()
    [plain] = payload["trusted_evidence"]["items"]
    assert "dates" not in plain
    assert plain["snapshot_format"] is None

    dated = replace(
        reasoning_response_from_dict(payload),
        trusted_evidence=build_evidence_bundle(_result(_hit()), EvidencePolicy(relative_dates=True)),
    )
    [item] = json.loads(json.dumps(dated.to_dict()))["trusted_evidence"]["items"]
    assert _phrases(item.get("dates")) == DATES


def test_a_reasoning_response_reads_back_with_the_dates_it_was_written_with() -> None:
    evidence = build_evidence_bundle(_result(_hit()), EvidencePolicy(relative_dates=True))
    assert _phrases(evidence.items[0].dates) == DATES
    written = replace(
        reasoning_response_from_dict(_answered_payload()),
        trusted_evidence=evidence,
        trust_state=evidence.trust_state,
        citations=(),
    )

    read = reasoning_response_from_dict(json.loads(json.dumps(written.to_dict())))

    assert read.trusted_evidence == evidence


def test_the_command_line_shows_the_dates_under_the_hit(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(RELATIVE_DATES_ENV, raising=False)
    _print_result(_result(_hit()))
    assert "dates:" not in capsys.readouterr().out
    monkeypatch.setenv(RELATIVE_DATES_ENV, "1")
    _print_result(_result(_hit()))
    lines = [line.strip() for line in capsys.readouterr().out.splitlines() if "dates:" in line]
    assert lines == [
        "dates: yesterday = 2023-05-09; two weeks ago = about 2023-04-26 "
        "(worked out from said_at 2023-05-10, not in the text)"
    ]


def test_the_command_line_evidence_holds_the_dates(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def item() -> dict[str, Any]:
        _print_evidence(_result(_hit()), max_items=3)
        return json.loads(capsys.readouterr().out)["bundle"]["items"][0]

    monkeypatch.delenv(RELATIVE_DATES_ENV, raising=False)
    assert "dates" not in item()
    monkeypatch.setenv(RELATIVE_DATES_ENV, "1")
    assert _phrases(item().get("dates")) == DATES


def test_the_adapters_carry_the_dates_and_do_not_embed_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RELATIVE_DATES_ENV, raising=False)
    assert RELATIVE_DATES_KEY not in trust_metadata(_hit())
    assert not default_evidence_policy().relative_dates
    monkeypatch.setenv(RELATIVE_DATES_ENV, "1")
    metadata = trust_metadata(_hit())
    assert _phrases(metadata.get(RELATIVE_DATES_KEY)) == DATES
    assert default_evidence_policy().relative_dates
    assert RELATIVE_DATES_KEY in embedding_excluded_keys(metadata)


def test_the_adapters_do_not_embed_said_at() -> None:
    """`red_proofs.toml#relative-dates-adapter-embeds-said-at`."""
    assert SAID_AT_KEY in embedding_excluded_keys({SAID_AT_KEY: "2023-05-10"})
    assert SAID_AT_KEY not in embedding_excluded_keys({})


def test_a_misspelt_switch_is_refused(store: Any, tmp_path: Path) -> None:
    _indexed(store, tmp_path / "mem", "2023-05-10")
    with pytest.raises(ValueError, match=RELATIVE_DATES_ENV):
        _served(search_memory, store, {RELATIVE_DATES_ENV: "maybe"})


def test_the_command_line_refuses_a_misspelt_switch_before_it_loads_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _quiet_environment(monkeypatch)
    monkeypatch.setenv(RELATIVE_DATES_ENV, "maybe")
    monkeypatch.setattr(search_cmd, "_make_embedder", _reached("the embedder"))
    with pytest.raises(SystemExit) as caught:
        search_cmd._cmd_search(_cli_args())
    assert str(caught.value.code) == (
        "recall search: RECALL_RELATIVE_DATES='maybe' is not a boolean; expected true or false"
    )


def _startup_refusal(env: dict[str, str]) -> str | None:
    """Why the server would not start, so a refusal fails a test on its assertion."""
    try:
        _validate_runtime_options(env)
    except ValueError as exc:
        return str(exc)
    return None


@pytest.mark.parametrize(
    ("value", "enabled"), [("", False), (" ", False), ("0", False), ("1", True)], ids=["empty", "blank", "off", "on"]
)
def test_the_server_starts_with_each_value_a_request_accepts(value: str, enabled: bool) -> None:
    env = {RELATIVE_DATES_ENV: value}
    assert relative_dates_enabled(env) is enabled
    assert _startup_refusal(env) is None


def test_the_server_refuses_a_misspelt_switch_at_startup() -> None:
    with pytest.raises(ValueError, match=f"{RELATIVE_DATES_ENV}='maybe' is not a boolean"):
        _validate_runtime_options({RELATIVE_DATES_ENV: "maybe"})
