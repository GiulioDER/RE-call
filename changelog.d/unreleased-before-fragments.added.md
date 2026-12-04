* An optional repair-rule shadow observer finds explicit rules in trusted candidates
  before evidence packing and records source offsets for one configured tenant.

* `RECALL_ANSWERABILITY_JUDGE_MODE=gate`, off by default, lets the answerability judge withhold an
  answer as well as admit one. It admits as `admit` does, and it also judges top hits the calibrated
  threshold passed: when the judge says they do not state the answer, each of them gets the new
  verdict `not_stated`, and a result left with no `ok` hit abstains. A judge fault (`failed`,
  `unparsed`) withholds nothing. On one code tenant the stock gate answered 86 of 118 questions about
  the codebase whose answer it does not hold; the judge said not stated on 79 of them, and on 13 of
  105 gold questions answered with a gold hit, where two blind auditors found the answer unstated in
  all 13. It needs `RECALL_ANSWERABILITY_JUDGE=1` and sends the top hits to OpenRouter on every
  trusted retrieval with an `ok` or `low_confidence` top hit.
* With the answerability judge on, a `not_stated` verdict on evidence the calibrated threshold
  passed is logged at INFO on the `recall.answerability` logger: the generation, a SHA-256 of the
  query, and each judged hit's chunk id, confidence and verdict, never the query or chunk text.
  These are the searches where retrieval is confident and the judge disagrees. Nothing else
  changes.

* `python scripts/check` checks the feature map, documentation, escape comments and red proof
  ledger. It also checks the import graph when `grimp` is installed, rewrites the generated maps
  for the checks it runs, and reports what to fix.
  `scripts/new <kind> <id>` starts a feature from its kind's starting example: it prints the example
  and the full recipe, and writes the stub map entry, `verify` file and index line, which
  `scripts/check` refuses until every placeholder is filled. Scaffolding preserves valid TOML
  formatting and refuses conflicting output paths before writing. The `verify` files moved from
  `.claude/skills/verify-recall/references/features/` to `docs/verify/`: Claude Code asks before
  every agent edit under `.claude/`, so an agent could not fill the stubs there and ended with
  `scripts/check` red. `AGENTS.md` opens with these two commands, and no agent-facing document
  tells an agent to run the checkers one by one, the red proof ledger's script included.
* `GLOSSARY.md` names the project's concepts (tenant, generation, verdict, abstain, refusal and
  the rest) and the one word to use for each, and `docs/adr/` records the first two decisions
  with the options they rejected: strict trust by default, and the pipeline fingerprint as an
  index's identity. Agents and contributors read the same vocabulary, and a rejected option is
  not proposed again without a new record.

* `RECALL_ANSWERABILITY_JUDGE_MODE=admit`, off by default, lets the answerability judge admit what
  the calibrated threshold alone refused. When a retrieval's top hits include a `low_confidence`
  one, they go to the judge, and a `stated` verdict turns each such hit `ok`, so search, evidence
  and the reasoning query answer from it instead of abstaining. Other refusals stand, untrusted
  results are never judged, and the default `annotate` mode is unchanged. On one code tenant the
  threshold refused 66 queries whose answer was in the top 5; the judge admitted 51 of them while
  admitting 0 of 103 off-topic and 2 of 32 in-codebase unanswerable queries. It needs
  `RECALL_ANSWERABILITY_JUDGE=1` and sends the top hits to OpenRouter on each such retrieval.

* Normal MCP search and evidence can opt into Voyage admission for one approved public tenant.
  Selection respects an 8,000-token reader message cap and keeps the original citation order.

* The hosted Textual variant uses Voyage `rerank-3-lite` to choose which attributed turns fit an
  8,000-token evidence budget. It presents selected turns in retrieval order and falls back to
  the same packing rule in original rank order if the provider is unavailable.
