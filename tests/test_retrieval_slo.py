from pathlib import Path
import re

from recall.retrieval_slo import QUALITY_RETRIEVAL_SLO

_DOC = Path(__file__).resolve().parents[1] / "docs" / "RETRIEVAL_SLO.md"


def _policy_table() -> dict[str, str]:
    """The `Policy | Value` rows of the quality profile decision table."""
    rows = re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", _DOC.read_text(encoding="utf-8"), re.MULTILINE)
    return dict(rows)


def _number(text: str) -> float:
    match = re.search(r"[\d,.]+", text)
    assert match is not None, text
    return float(match.group().replace(",", ""))


def test_quality_slo_matches_the_published_policy_table() -> None:
    """Red proof, in prose because a ledger row can only mutate a def and this is a constant:
    `p95_ms=2_100` in `QUALITY_RETRIEVAL_SLO` failed the p95 assertion, then passed restored."""
    table = _policy_table()
    assert QUALITY_RETRIEVAL_SLO.profile == "quality"
    assert QUALITY_RETRIEVAL_SLO.p95_ms == _number(table["Served warm request p95"])
    assert QUALITY_RETRIEVAL_SLO.p99_ms == _number(table["Served warm request p99"])
    assert QUALITY_RETRIEVAL_SLO.max_offered_concurrency == _number(
        table["Recommended offered concurrency"]
    )
    assert QUALITY_RETRIEVAL_SLO.max_rss_bytes == round(
        _number(table["Maximum process RSS alert"]) * 1024**3
    )
    error = table["Error rate alert"]
    assert QUALITY_RETRIEVAL_SLO.max_error_rate == _number(error) / 100
    assert QUALITY_RETRIEVAL_SLO.alert_window_minutes == _number(error.split("over")[1])
