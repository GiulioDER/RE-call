"""Probes: the operator's registry, the two kinds of measurement and the four fixed parsers."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from recall.fact_probes import (
    PROBE_OUTPUT_CAP,
    SIGNED_MAX_AGE_S,
    Probe,
    ProbeError,
    capture,
    load_registry,
    parse,
    read_key,
    sign,
    verify_signed,
)

NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


def registry(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "probes.toml"
    path.write_text(body, encoding="utf-8")
    return path


BASE = """
[[probe]]
id = "port"
tenant = "memory"
namespace = "ops"
subject = "billing service"
predicate = "port"
"""


def test_a_file_probe_is_captured_with_its_digests(tmp_path: Path) -> None:
    (tmp_path / "port.txt").write_text("listening on 5433\n", encoding="utf-8")
    path = registry(tmp_path, BASE + f"""kind = "file"
path = {json.dumps(str(tmp_path / "port.txt"))}
parser = "number"
pattern = "on (\\\\d+)"
ttl_seconds = 3600
""")
    probe = load_registry(path)["port"]
    observation = capture(probe, now=NOW, writer="stdio", session_id="s1")
    assert observation.value == 5433 and observation.provenance == "captured-server"
    assert observation.expires_at == NOW + timedelta(hours=1)
    assert observation.output_sha256 is not None and len(observation.output_sha256) == 64
    assert observation.probe_sha256 == probe.definition_sha256
    assert observation.method == "probe port (file, number)"


def test_a_command_probe_runs_its_argv_without_a_shell(tmp_path: Path) -> None:
    argv = [sys.executable, "-c", "print('{\"db\": {\"port\": 5432}}')"]
    path = registry(tmp_path, BASE + f"""kind = "command"
argv = {json.dumps(argv)}
parser = "json_pointer"
pointer = "/db/port"
""")
    observation = capture(load_registry(path)["port"], now=NOW, writer="stdio", session_id="s1")
    assert observation.value == 5432


def test_a_failing_or_oversized_command_records_nothing(tmp_path: Path) -> None:
    failing = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="port", kind="command",
                    parser="exact", argv=(sys.executable, "-c", "import sys; sys.exit(3)"))
    with pytest.raises(ProbeError, match="exited 3"):
        capture(failing, now=NOW, writer="w", session_id="s")
    big = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="port", kind="command",
                parser="exact", argv=(sys.executable, "-c", f"print('x' * {PROBE_OUTPUT_CAP + 1})"))
    with pytest.raises(ProbeError, match="exceeds"):
        capture(big, now=NOW, writer="w", session_id="s")


@pytest.mark.parametrize(
    ("parser", "pattern", "pointer", "output", "value"),
    [
        ("exact", "", "", b"  v2 \n", "v2"),
        ("regex", "version=(\\S+)", "", b"version=2.4.1 ok", "2.4.1"),
        ("number", "rate (\\S+)", "", b"rate 0.25", 0.25),
        ("json_pointer", "", "/a~1b/0", b'{"a/b": [7]}', 7),
    ],
)
def test_each_parser_reads_one_value(
    parser: str, pattern: str, pointer: str, output: bytes, value: object
) -> None:
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path="unused", parser=parser, pattern=pattern, pointer=pointer)
    assert parse(probe, output) == value


def test_a_parser_that_reads_nothing_raises() -> None:
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path="unused", parser="regex", pattern="port (\\d+)")
    with pytest.raises(ProbeError, match="found nothing"):
        parse(probe, b"no number here")


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ('{"caf\\u00e9": "private", "cafe\\u0301": 2}', "mapping keys collide"),
        ('["private", NaN]', "non-finite"),
        ('"private\\u0000"', "NUL"),
        ('{"private": [{"\\u0000": 1}]}', "NUL"),
    ],
    ids=["twin-keys", "nan", "nul", "nested-nul-key"],
)
def test_a_local_capture_refuses_a_value_that_cannot_be_signed(
    tmp_path: Path, value: str, problem: str
) -> None:
    """`recall observe` signs what `capture` returns and reports its `ProbeError`, which names the
    problem and not the value.

    Red proof: red_proofs.toml#observation-probe-value-requires-canonical-data and
    red_proofs.toml#probe-value-nul-accepted
    """
    reading = tmp_path / "reading.json"
    reading.write_text(f'{{"x": {value}}}', encoding="utf-8")
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path=str(reading), parser="json_pointer", pointer="/x")
    with pytest.raises(ProbeError, match=problem) as refused:
        capture(probe, now=NOW, writer="w", session_id="s", provenance="captured-local")
    assert "private" not in str(refused.value)


@pytest.mark.parametrize("output", ["9" * 5000, "[" * 1_000_000], ids=["long-integer", "deep"])
def test_json_that_python_refuses_to_read_is_a_probe_error(output: str) -> None:
    """An integer past Python's digit limit and a list nested past its recursion limit are refused by
    name, as text that is not JSON is.

    Red proof: red_proofs.toml#probe-json-reader-errors-escape
    """
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x",
                  kind="file", path="unused", parser="json_pointer", pointer="/0")
    refused: Exception | None = None
    try:
        parse(probe, output.encode())
    except (ValueError, RecursionError) as exc:
        refused = exc
    assert isinstance(refused, ProbeError), type(refused)
    assert "not JSON" in str(refused)


def test_a_list_index_is_a_plain_decimal() -> None:
    """A pointer token that Python calls a digit but cannot read as a number names nothing.

    Red proof: red_proofs.toml#probe-pointer-index-superscript
    """
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x",
                  kind="file", path="unused", parser="json_pointer", pointer="/\u00b2")
    refused: Exception | None = None
    try:
        parse(probe, b"[1, 2, 3]")
    except ValueError as exc:
        refused = exc
    assert isinstance(refused, ProbeError), repr(refused)
    assert "names nothing" in str(refused)


def test_number_parser_preserves_decimal_precision() -> None:
    """red_proofs.toml#observation-number-parser-preserves-decimal-precision"""
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x",
                  kind="file", path="unused", parser="number", pattern="value=(.+)")
    assert parse(probe, b"value=0.123456789012345678901") == "0.123456789012345678901"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ('kind = "file"\npath = "/x"\nparser = "exact"\nshell = "rm"\n', "unknown fields"),
        ('kind = "command"\nargv = []\nparser = "exact"\n', "needs argv"),
        ('kind = "command"\nargv = ["cat", "/x"]\nparser = "exact"\n', "absolute path"),
        ('kind = "file"\npath = "/x"\nparser = "regex"\npattern = "(a)(b)"\n', "exactly one capture group"),
        ('kind = "file"\npath = "/x"\nparser = "model"\n', "parser must be one of"),
        ('kind = "file"\npath = "/x"\nparser = "exact"\nttl_seconds = 0\n', "ttl_seconds"),
        pytest.param(
            'kind = "file"\npath = "/x"\nparser = "exact"\nttl_seconds = 999999999999\n', "ttl_seconds", id="ttl-too-large"
        ),
        pytest.param('kind = "file"\npath = "/x\\u0000"\nparser = "exact"\n', "NUL", id="nul"),
    ],
)
def test_a_malformed_registry_is_refused_whole(tmp_path: Path, extra: str, message: str) -> None:
    """Red proof: red_proofs.toml#probe-ttl-unbounded and red_proofs.toml#probe-registry-nul-accepted"""
    with pytest.raises(ProbeError, match=message):
        load_registry(registry(tmp_path, BASE + extra))


def test_a_set_valued_predicate_cannot_be_probed(tmp_path: Path) -> None:
    body = BASE.replace('predicate = "port"', 'predicate = "email"') + 'kind = "file"\npath = "/x"\nparser = "exact"\n'
    with pytest.raises(ProbeError, match="single-valued"):
        load_registry(registry(tmp_path, body))


def test_a_probe_registered_twice_is_refused(tmp_path: Path) -> None:
    entry = BASE + 'kind = "file"\npath = "/x"\nparser = "exact"\n'
    with pytest.raises(ProbeError, match="registered twice"):
        load_registry(registry(tmp_path, entry + entry))


KEY = b"k" * 32


def local(tmp_path: Path, value: str = "5433") -> Probe:
    (tmp_path / "port.txt").write_text(value, encoding="utf-8")
    return Probe(id="port", tenant="memory", namespace="ops", subject="billing service",
                 predicate="port", kind="file", parser="number", pattern="(\\d+)",
                 path=str(tmp_path / "port.txt"), ttl_seconds=60)


def test_a_signed_local_observation_verifies_only_unchanged_fresh_and_under_its_key(
    tmp_path: Path,
) -> None:
    """red_proofs.toml#observation-signature-unchecked"""
    observation = capture(local(tmp_path), now=NOW, writer="cli", session_id="s1",
                          provenance="captured-local")
    signed = sign(observation, KEY)
    back = verify_signed(signed, KEY, now=NOW + timedelta(seconds=SIGNED_MAX_AGE_S))
    assert (back.value, back.provenance, back.tenant_id, back.observation_id) == (
        5433, "captured-local", "memory", observation.observation_id)
    assert back.expires_at == NOW + timedelta(seconds=60)

    def refusal(text: str, key: bytes = KEY, now: datetime = NOW) -> str:
        try:
            verify_signed(text, key, now=now)
        except ProbeError as exc:
            return str(exc)
        return "accepted"

    body, mac = signed.split(".")
    forged = sign(capture(local(tmp_path, "5432"), now=NOW, writer="cli", session_id="s1",
                          provenance="captured-local"), b"x" * 32).split(".")[0]
    for text in (f"{forged}.{mac}", signed + "0", body):
        assert "does not verify" in refusal(text), text
    assert "does not verify" in refusal(signed, key=b"y" * 32)
    assert "observed within" in refusal(signed, now=NOW + timedelta(seconds=SIGNED_MAX_AGE_S + 1))
    server = sign(capture(local(tmp_path), now=NOW, writer="cli", session_id="s1"), KEY)
    assert "must be captured-local" in refusal(server)


def test_a_short_or_missing_key_is_refused(tmp_path: Path) -> None:
    (tmp_path / "short.key").write_bytes(b"k" * 31)
    with pytest.raises(ProbeError, match="fewer than 32 bytes"):
        read_key(tmp_path / "short.key")
    with pytest.raises(ProbeError, match="cannot be read"):
        read_key(tmp_path / "absent.key")
