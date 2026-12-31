# Reasoning API

Session 5 adds a typed Python reasoning entry point in `recall.reasoning`.
The request, provider interfaces, and graph expansion result live in `recall.reasoning_contracts`
and are exported through `recall.reasoning`.

## Public API Specification

Primary entry point:

```python
from recall.reasoning import reason

response = reason(request)
```

Request type: `ReasoningRequest`

Fields:

1. `query`: natural language query.
2. `tenant_id`: tenant boundary the result must remain inside.
3. `generation`: `GenerationSelection` with optional `generation_id`, `pipeline_fingerprint`, and `corpus_fingerprint`.
4. `as_of`: optional valid time instant. Graph traversal rejects temporal edges and neighboring
   chunks outside their effective validity window before ranking and budget admission, the planner
   evaluates validity at it, and the dated answer prompts use it as the question date (the moment
   of the call when unset). The MCP retriever does not evaluate seed retrieval at it.
5. `known_as_of`: optional transaction time constraint. Retriever ports should pass this through to `trusted_search(..., known_as_of=...)`.
6. `policy`: `ReasoningPolicy`.
7. `budget`: `ReasoningBudget`, shared with the planner. Its default graph limits are selected by
   query category: list recall favors breadth and entity diversity, temporal queries use a tight
   candidate window, and multi hop queries receive more planner steps. `max_graph_entities` bounds
   distinct neighboring entities during semantic expansion.
8. `evidence_policy`: `EvidencePolicy`, shared with evidence assembly.
9. `providers`: `ReasoningProviderPorts`.

## Routing from retrieval, added 2026-09-01

`recall_search` appends a library-authored `NEXT:` sentence to `SearchResult.advice` naming
`recall_reasoning_query`, on two signals and no others: an abstention that is NOT a corpus gap (a
candidate exists but no version of it is trustworthy), and a result carrying superseded matches.

🔑 **This routes the AGENT, not the request.** No model runs on the retrieval path, no search
escalates itself, and the commitment that no retrieval command enters reasoning mode by omission
is unchanged: nothing enters reasoning mode, the caller is told when it is worth choosing.

Three conditions, each guarded in `tests/test_reasoning_routing.py`:

* a **corpus gap does not route** — reasoning over evidence that does not exist reaches the same
  abstention having spent a model call, and a note on every result is one an agent learns to skip;
* an ordinary uncontested hit does not route, for the same reason;
* the note appears only where the deployment actually SERVES `recall_reasoning_query`. The
  `search` and `read` presets in `recall_mcp/tool_surface.py` exclude it, and naming an absent
  tool costs the agent a turn to discover. `search_memory(reasoning_available=...)` defaults to
  False, so every library, CLI and benchmark caller is unchanged.

Why it was needed: measured 2026-08-27 across 112 agent sessions with memory available
(`docs/preregistrations/2026-08-27-tool-definition-context-cost.md`), agents called exactly one
tool, `recall_search`, 139 times, and never invoked the other seventeen. A capability reachable
only by choosing an unfamiliar tool was, empirically, not reachable.

The note text is a constant and carries no corpus bytes, for the reason
`tests/test_advice_injection.py` documents: `advice` is the field the agent is told to obey, so
corpus-controlled text must never reach it. The superseding file name stays in `superseded_by`,
as data.

Provider ports:

1. `retriever`: required, returns `TrustedResult`.
2. `graph_provider`: optional, returns `ReasoningGraphProjection`.
3. `proposal_provider`: optional, returns proposals or a `ProposalProtocolReport`.
4. `answer_provider`: optional, consumes the existing evidence prompt pair and returns `AnswerEnvelope` JSON.
   `recall_reasoning_query` and `recall reasoning query` / `trace` supply whichever adapter
   `RECALL_REASONING_ANSWER_PROVIDER` selects (ollama by default, openrouter for a hosted
   endpoint) when `RECALL_REASONING_ANSWER_ENABLED=1`,
   and passes nothing otherwise, so the tool abstains with `refusal_reason="no_answer_provider"`
   exactly as before. `reason()` calls the provider it is given and checks no egress permission.
   `recall.application.reasoning_api.reasoning_query`, which the MCP tool and the CLI use, applies
   the rule first: with a source policy, it withholds a hosted model from a caller not allowed
   egress; the run abstains with `refusal_reason="egress_not_allowed"` and keeps its evidence. A
   model whose base URL is `localhost` or a loopback address is on this host and needs no egress,
   unless its name is one Ollama runs on its cloud (tag `cloud`, or a tag ending in `-cloud`);
   a provider object passed to `reasoning_query` counts as hosted unless its `is_local` is `True`.
   A direct caller of `reason()` applies `recall.security_policy.caller_provider` itself, which
   reads `is_local` the same way. When that returns `None` for a provider the caller has configured,
   the caller passes no `answer_provider` and sets `answer_withheld=True`, which gives the same
   refusal reason.
   `recall_reasoning_audit` never supplies one: it reports what the
   deterministic layer refuses and must not spend a model call to do it.
5. `expansion_provider`: optional, returns bounded untrusted retrieval proposals. `reason()` uses it
   as given, so a direct caller applies `caller_provider` to it too. `reasoning_query` accepts no
   expansion provider object: with `expand_retrieval=True` it resolves the model from
   `RECALL_REASONING_EXPANSION` and its related settings and applies the same rule. Without a
   provider only the depth pass can run. When the run reaches the model stage without a depth
   result, `diagnostics.retrieval_expansion.fallback_reason` reports `egress_not_allowed` if
   policy withheld the configured model and `expansion_provider_unavailable` if expansion is
   disabled in the provider settings. A direct caller sets `expansion_withheld=True` when it
   withholds a configured provider.
6. `expansion_retriever`: optional, executes proposals and must preserve tenant, generation, trust,
   and calibration binding.
7. `graph_expansion_provider`: required when `policy.graph_expansion` is `one_hop`; without it the
   run abstains with `GRAPH_NOT_READY`. Returns `SemanticGraphExpansionResult`. Its retrieval must
   match every identity field the request pins and the tenant, generation, pipeline and corpus of
   the seed retrieval it expanded; otherwise the seed is kept and the run abstains with
   `GRAPH_PROVIDER_ERROR`. Any readiness other than `ready` becomes the run's `refusal_reason`.

Response type: `ReasoningResponse`

Fields include outcome, answer or clarification request, trusted evidence, inference proposals, provider failures, reasoning trace, contradictions, unsupported gaps, citations, calibration identity, generation identity, trust state, refusal reason, and diagnostics.

Retrieval expansion is depth first and bounded to two retrieval rounds, one provider call, and at
most three generated queries. A successful depth pass that no longer reports an evidence gap skips
the model provider. Provider input is bounded before serialization. Expansion proposals never
become evidence or citations until normal trusted retrieval accepts them.

Provider failures are structured records rather than exceptions in the public response. A proposal provider outage, timeout, or malformed provider report returns `outcome="needs_review"` with `refusal_reason="provider_failure"`, includes `provider_failures`, and does not invoke the answer provider.

Outcomes are distinct:

1. `answered`
2. `abstained`
3. `needs_clarification`
4. `needs_review`
5. `corrected`, only under the opt-in `dated-premise` answer profile
   (`RECALL_REASONING_ANSWER_PROFILE=dated-premise`): the question assumed something the evidence
   shows is no longer current. `premise_correction` says what and what the evidence says instead,
   with citations; `answer` may be null. When the question retrieved a superseded memory whose
   successor is in the evidence, the response's `diagnostics.premise_notice` names that successor's
   chunks; they are given to the reader and, when the reader leaves a correction uncited, become its
   citations (`diagnostics.premise_citations_from_notice`). A correction that cites nothing is
   refused like an uncited answer.

Policies:

1. `retrieval_only`: returns the evidence bundle after certification checks pass and never invokes the answer provider. If certification fails, it abstains with `refusal_reason="uncertified_evidence"` (the MCP strict path raises the trust failure instead).
2. `evidence_assembly`: assembles trusted evidence and may call the answer provider.
3. `proposal_assisted`: requires a graph provider, records proposals, runs bounded planning, then may call the answer provider.
4. `review_required`: same as proposal assisted, but returns `needs_review` when proposals are present.

The built in local adapter uses Ollama's native `/api/chat` endpoint, including its strict JSON
schema and `think` switch. Configure it with `RECALL_REASONING_ANSWER_BASE_URL`,
`RECALL_REASONING_ANSWER_MODEL`, `RECALL_REASONING_ANSWER_TIMEOUT`,
`RECALL_REASONING_ANSWER_MAX_TOKENS`, `RECALL_REASONING_ANSWER_REVISION`, and
`RECALL_REASONING_ANSWER_THINKING`. It is disabled unless `RECALL_REASONING_ANSWER_ENABLED=1`.

A second adapter, `OpenAICompatibleAnswerProvider`, calls any OpenAI-compatible
`/chat/completions` endpoint and defaults to `https://openrouter.ai/api/v1`. Select it with
`RECALL_REASONING_ANSWER_PROVIDER=openai` and give it `RECALL_REASONING_ANSWER_API_KEY`. It
sends `temperature=0` and `response_format={"type": "json_object"}`, and sends no
`reasoning_effort`, which is an OpenAI-specific field a non-OpenAI model behind a gateway can
reject.

⚠️ The bare `RECALL_REASONING_API_KEY` is accepted as a LEGACY fallback, for hand-written or
pre-0.11 `.env` files. It is **not** what `recall setup` writes: the wizard writes the
`RECALL_REASONING_EXPANSION_*` spellings, deliberately, because the bare pair is shared between
reasoning arms. A wizard-configured install must therefore set
`RECALL_REASONING_ANSWER_API_KEY` explicitly. Text here claimed the opposite until 2026-09-01,
which would have sent an operator who ran the wizard into a refusal.

⚠️ The two adapters are not interchangeable by base URL. `_NativeOllamaClient` rewrites the
path to `<base>/api/chat` and attaches no `Authorization` header, so pointing the ollama
backend at OpenRouter produces an unauthenticated POST to a path that does not exist.
`RECALL_REASONING_ANSWER_PROVIDER` is what chooses between them. Until 2026-08-31 this
paragraph named that variable while nothing read it; wiring the port is what surfaced that.

Cost is recorded as null unless `RECALL_REASONING_ANSWER_COST_PER_1K_TOKENS` is set. The Ollama
adapter records `0.0`, which is true of local inference and would be a false money claim for a
hosted call. Provider failures are sanitized and never promote evidence.
A local Qwen3 4B model is a suitable starting point for an 8 GB GPU; measure latency and answer
quality on the target machine before enabling it for regular use.

## Original Model Query Construction

`recall_query_construction_challenge` is an additive, read only MCP tool. The first call accepts
`original_prompt` and the original retrieval `query`, then returns a bounded challenge prompt,
trusted retrieval context, and the current generation identity. The calling model answers with the
declared frame fields, then calls the same tool again with `frame` and
`expected_generation_id`.

The continuation frame is a proposal only. The server accepts only bounded JSON fields, limits
each query to 2,000 characters, permits two construction rounds and three candidates per round,
and refuses a continuation whose generation, pipeline, or corpus binding changed. The response
reports accepted and rejected candidates, retrieval calls, model calls, graph diagnostics, and
fallback reasons.

The response `status` is `challenge` (a challenge prompt for the model) or `complete` (final
trusted retrieval). Two statuses end a call early: `refused`, with `refusal_reason`
`generation_mismatch`, when `expected_generation_id` is not the active generation, returned before
any retrieval; and `fallback`, with `refusal_reason` `invalid_frame`, when the frame does not
parse, returned with the baseline retrieval and no candidate retrieval.

The `original_loop` arm retrieves the model's single revised query. The `pyramid` arm deterministically
derives up to three literal, intent, anchor, or decomposition candidates from the frame. All model
text and controller output remains a proposal. Only ordinary trusted retrieval can become evidence.
The controller permits two rounds, three candidates per round, and one challenge per round. A
generation mismatch refuses continuation before retrieval. Graph expansion is deferred until a
constructed query has produced trusted seed evidence. The reported new trusted IDs and count
compare the final returned retrieval with the original query, including any trusted hits the
graph hop added. When a trusted candidate retrieval has already embedded the exact query scored by
the graph hop, that hop reuses its query vector.

For public MCP reasoning with `graph_expansion=one_hop`, the retrieval boundary uses a wider hybrid
pool of 20, expands from the top 8 provisional direct hits, scores the bounded graph candidates,
protects that direct prefix, and caps the assembled context at 10 items before the single trust
evaluation. This keeps graph expansion before final evidence selection while preserving the trust
layer as the final authority on evidence.

The reproducible remote runner is
`scripts/run_query_construction_batch.py`. It calls the original DeepSeek model through the same
OpenRouter settings used by the earlier replay and records challenge prompts, frames, provider
metadata, tool responses, generation identities, graph diagnostics, and scoring inputs. The runner
does not send gold labels to either model or MCP.
Set the SSH alias and served index directory using the [live benchmark runner settings](ENVIRONMENT.md#live-benchmark-runners).

## Compatibility Matrix

| Surface | Compatibility result |
| --- | --- |
| `trusted_search` | No signature change. Direct retrieval callers see no behavior change. |
| `TrustedResult` | No field changes. Reasoning consumes it as input. |
| `EvidenceBundle` | No field changes. Reasoning reuses `build_evidence_bundle`. |
| `generate_from_evidence` | No behavior change. Reasoning uses the same prompt rendering, answer parsing, citation normalization, and citation validation helpers without invoking the wrapper that rebuilds evidence. |
| LangChain and LlamaIndex adapters | No changes required. Existing trust state tests still pass. |
| MCP search and evidence tools | No response shape change in this session. They can consume `recall.reasoning` later. |
| Package exports | Additive exports only, sorted `__all__` retained. |

## Answer Validation Test Report

Focused command:

```powershell
python -m pytest tests/test_reasoning_api.py tests/test_evidence.py tests/test_reasoning_planner.py tests/test_integrations_agent_tool_contract.py tests/test_evidence_wiring.py tests/test_mcp_service_search.py tests/test_mcp_smoke.py
```

Result: `70 passed`.

Covered cases:

1. Valid answer requires a trusted citation.
2. Demoted memories cannot be cited.
3. Unretrieved memories cannot be cited.
4. Proposal ids cannot satisfy citation requirements.
5. Cross tenant and cross generation retrieval is refused.
6. Strict policy abstains on degraded trust state before generation.
7. `retrieval_only` does not invoke the answer provider.
8. `review_required` returns `needs_review`, not a generic failure.
9. Empty query returns `needs_clarification` before retrieval.
10. Malformed answer provider output is rejected.
11. Response serialization is strict JSON safe and round trips through `reasoning_response_from_dict`.
12. Deserialization rejects missing or mismatched nested trust state.
13. Deserialization rejects nonfinite numeric strings in diagnostics, evidence, and proposal confidence fields.

Lint command:

```powershell
python -m ruff check recall/reasoning.py tests/test_reasoning_api.py recall/__init__.py
```

Result: `All checks passed!`

Typecheck command:

```powershell
python -m mypy recall/reasoning.py
```

Result: `Success: no issues found in 1 source file`

## Security And Prompt Boundary Review

Evidence remains source only when it is present in a trusted `EvidenceBundle`. The reasoning API does not promote inference proposals into corpus metadata and does not treat proposal ids as citable evidence.

Boundary checks:

1. Retrieval tenant, generation, pipeline fingerprint, and corpus fingerprint are checked against every field the request specifies; a retrieval that leaves a pinned field unset is refused.
2. Graph tenant, generation, pipeline fingerprint, and corpus fingerprint are checked before proposal assisted planning.
3. Proposal `generation_id` must match the graph generation.
4. Proposal source evidence ids must resolve to graph node ids.
5. Answer generation still uses the existing fixed system prompt and JSON escaped evidence payload from `recall.evidence`.
6. Provider output is parsed by the existing strict envelope parser and validated against trusted evidence item ids only.
7. Abstain, review, and clarification outcomes are represented separately.
