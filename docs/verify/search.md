# Search and the trust gate

Search ranks the store's chunks for a question, and the trust gate decides whether any of them may
be served: certified answer, abstention, or a refusal with a code.

**Sub-features:**

- `search-strict`: the default; an uncertified store is refused with a code on stderr, exit 5.
- `search-development`: `RECALL_TRUST_MODE=development` retrieves anyway and marks every result
  `[DEGRADED:<code>]`. Exit 0 means the command served results without abstaining. Exit 4 means
  the search abstained. A dependency failure can still refuse with exit 5.
- `search-certified`: an answer (exit 0) or an abstention (exit 4). Needs a certified calibration.
- `search-memo-scope`: a hit carries its memo's `scope:` line, as `rule_scope` over MCP and as a
  `scope:` line on the command line.
- `search-upcoming`: with `RECALL_UPCOMING_EVIDENCE` enabled, `recall_search` lists relevant memories
  whose period has not started in `upcoming.candidates`. See [API.md](../API.md) for exclusions.
  Needs a certified calibration.

## Reach it

Run `recall search "<question>"` against the store, optionally with `RECALL_TRUST_MODE=development`.

## Drive it

The nightly walk drives the steps below through `control_recall.py` and checks each end state (`walk.py`). This block runs the feature's own tests and exits 0 when it works:

```verify
python -m pytest -q tests/test_guards.py tests/test_evidence.py tests/test_evidence_textual_compact.py tests/test_strict_trust_search.py tests/test_answerability.py tests/test_answerability_shadow.py tests/test_delivery_record.py tests/test_vision_rerank.py tests/test_rule_scope_search.py tests/test_search_upcoming.py
```

- **Strict refusal.** Run `search --run <run> "how long do pricing snapshot cache entries live"`.
  `exit` is 5, `code` is `CALIBRATION_UNCERTIFIED` on a fresh run (`CALIBRATION_STALE` after a
  refresh changed the corpus), `rows` is empty.
- **Development ranking.** Add `--development`. `exit` is 0, `code` is the degradation code, and
  `rows` lists up to five results with `state`, `conf`, `cos` and `source`. An `ok` row printed as
  `ok?` keeps the state `ok` and adds `unconfirmed`: no near-miss coverage stands behind it.
- **Memo scope.** Run `write-memo --run <run> handbook_sitemap.md` with a text that opens with a front
  matter block holding `scope: "The docs monorepo only."`, then `refresh --run <run>`. Run
  `mcp --run <run> --development recall_search` with a query for the memo's rule: its hit's
  `rule_scope` is the text, and every other hit's is null. Run `search --run <run> --development`
  with the same query: `stdout` in its evidence file has `scope: The docs monorepo only.` once, under
  that hit.
- **Certified answer and abstention.** Unreachable with `hashing`. Prerequisite: a run launched with
  a real embedder where embedding is allowed. The vetted queries for that run are in
  `recall/quickstart.py` `DEMO_QUERIES`; the third must abstain.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim. For a drive through `control_recall.py`, name the run id and its `evidence/` files.

## Gotchas

- The strict refusal is printed to stderr and the degraded answer to stdout; `control_recall`
  reads both for `code`.
- `conf` is not `cos`: a superseded row can have the highest cosine and still lose (see supersession).
- If the opt-in folder-affinity prior is enabled, its centroids are computed under the same request
  scope as retrieval, including source-prefix restrictions.
- Development mode applies a fixed 0.5 demonstration threshold bound to nothing; its `state`
  values (`ok`, `low_confidence`) say nothing about a certified store.
- With `RECALL_ANSWERABILITY_JUDGE_MODE=gate` (judge on, paid), a row can also carry the verdict
  `not_stated`: the judge said the top hits do not state the answer, and the search abstains when
  no `ok` row is left. A `stated` verdict never promotes a `low_confidence` row.
