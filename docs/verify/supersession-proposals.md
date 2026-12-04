# Write-time supersession proposals

A lite refresh that indexes a new memo proposes the older memo it most likely replaces, and the person accepts or rejects the claim; only an accept writes `supersedes:`.

## Reach it

Write a memo into a lite store's memo folder and let it be refreshed (the MCP server before a search, or `recall lite refresh`). Look for the proposal in the refresh report, a claim reference or a terminal review hint in the prompt hook's context, or `pending_supersessions` in the next `recall_search` or `recall_evidence` reply. A successful reply carries the field in its result. When retrieval is refused, look for it in the `trust_refusal` error payload. Retrieval remains refused. The prompt hook checks claim references against a configured local Lite store. It can show a terminal review hint when it cannot check the current evidence. The proposal asks the person to review evidence from both memos. Run this recipe on a local Lite store without a source policy. An agent calls `recall_decide_supersession` with the claim, and the person answers in the client's dialog. A person at a terminal runs `recall lite review list`, `accept <claim>` or `reject <claim>`. See `docs/API.md` and `docs/LITE.md`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_supersession_proposals.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- The store's first build proposes nothing: only a memo new to an existing store has an older memo to replace.
- The subject rule's precision is not measured. A proposal is a question for the person, and a rejected claim is never proposed again.
- A client without MCP dialogs (elicitation) is answered with the `recall lite review` command for the person, never with a decision.
