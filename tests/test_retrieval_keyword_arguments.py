"""The shared search and evidence steps take every argument after the query by keyword."""

from __future__ import annotations

import inspect

import pytest

from recall.application import retrieval


@pytest.mark.parametrize(
    ("function", "positional"),
    [
        pytest.param(retrieval._run_pipeline, ["store", "embedder", "query"], id="run_pipeline"),
        pytest.param(retrieval._search_result, ["query"], id="search_result"),
        pytest.param(retrieval._evidence_result, ["query"], id="evidence_result"),
    ],
)
def test_every_parameter_after_the_query_is_keyword_only(function, positional) -> None:
    """`query` sits beside `source` and two `list[SearchHit]` arguments share one call, so a
    positional call that swaps two of them passes the type checker and answers the wrong request.
    red_proofs.toml#retrieval-evidence-result-arguments-positional
    red_proofs.toml#retrieval-pipeline-arguments-positional
    red_proofs.toml#retrieval-search-result-arguments-positional
    """
    parameters = inspect.signature(function).parameters
    assert [
        name
        for name, parameter in parameters.items()
        if parameter.kind is not inspect.Parameter.KEYWORD_ONLY
    ] == positional
