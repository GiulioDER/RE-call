# Semantic graph and related evidence

The derived evidence graph, the compiled graph, graph-first candidates and related evidence.

## Reach it

Run `recall graph --help`, or call `recall_related` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli graph --help >/dev/null
python -m pytest -q tests/test_graph_first.py tests/test_compiled_graph_artifact.py tests/test_related_caused_by.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
