# Agent plugins and registry listings

The Claude Code, Codex and directory plugins, and the MCP registry listings.

## Reach it

Install the plugin from the marketplace entry in `.claude-plugin/marketplace.json`, or the Codex plugin from `codex-plugin/`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_recall_skill_contract.py tests/test_directory_plugin.py tests/test_claude_code_plugin.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- A skill under `plugin/skills/` has a twin under `codex-plugin/skills/`; the contract test fails when they drift.
