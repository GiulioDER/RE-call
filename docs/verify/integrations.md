# Agent SDK and framework integrations

RE-call in Agent SDK apps, LangChain and LlamaIndex, and the Hermes and OpenCode plugins.

## Reach it

Import `recall_agent` in an Agent SDK app, or `recall.integrations.langchain` / `llamaindex`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_basic_trusted_search.py tests/test_recall_agent_descriptions.py tests/test_recall_agent_e2e.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Most framework adapter tests skip when their framework is not installed. Without `langchain_core`, the LangChain cases of `tests/test_integrations_untrusted_hits.py` fail instead. Without LlamaIndex, the LlamaIndex cases of `tests/test_integrations_source_policy.py` run the adapter over a stand-in; that file needs a test database, and its LangChain cases skip without `langchain_core`.
