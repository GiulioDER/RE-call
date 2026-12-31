## What this does and why

<!-- The "why" matters more than the "what" here — see CONTRIBUTING.md and the commit-message
     convention in `git log` (`type(scope): what changed — the reason`). -->

## Area touched

<!-- Retrieval / trust layer / embedders / MCP server / CLI / eval harness / multi-tenancy / other -->

## Checklist

- [ ] I wrote the implementer brief before coding and verified its scope and evidence on the candidate before opening this PR
- [ ] I have agreed to `CLA.md` (the Contributor License Agreement) in this pull request or an earlier one
- [ ] `ruff check .` passes
- [ ] `python scripts/check` passes for the checks listed in `AGENTS.md`
- [ ] The complete CI test suite passes against a real pgvector database, including its coverage
      threshold. The merge gate must be required; a targeted audit job is not sufficient.
- [ ] `pytest -v` passes against this checkout's own pgvector database
      (`eval "$(scripts/session-db.sh up)"`; there is no mock DB, and the suite drops tables, so never
      point it at the shared `docker compose` container)
- [ ] If a dependency changed: `uv lock` was run and the updated `uv.lock` is included (CI runs
      `uv lock --check` as a hard gate)
- [ ] New behavior has a test that was proven red against the pre-fix implementation or a deliberate
      plausible mutation, then green against this change. The red state is an assertion failure, not
      `ImportError`, collection, fixture setup, timeout, network, or an uncollected test. The PR
      records the test node ID, baseline or mutation, targeted production symbol, and failure reason,
      and only a failure that was actually observed: a test that could not be run red says so here
      The test asserts the actual invariant, not a value a shortcut fix could also satisfy (see the
      README's "Engineering" section for examples from this repo)
- [ ] `changelog.d/` has a new file holding the changelog entry, and the live document that describes the
      changed behavior is updated (see the standard in `AGENTS.md`)
- [ ] If this changes a published number (README claims table, `results/FINDINGS.md`,
      `docs/WRITEUP.md`) — the doc is updated in this PR, not left to drift
- [ ] If this fixes a defect that came from copying an example, is the example or its recipe fixed in
      this pull request?
- [ ] If this changes calibration, retrieval quality, or the trust layer — `make eval` was re-run
      and the result reviewed, not assumed unchanged
- [ ] If this is a risky change (see "How a pull request is reviewed" in `CONTRIBUTING.md`): the
      audit and the different-model review are posted here, and it has been open for 24 hours or
      names the exception that applies. The maintainer completes this line

## Evaluation impact (if applicable)

<!-- Paste the relevant row(s) from results/RESULTS.md or results/SCALE.md before/after, or state
     "no retrieval/trust-layer impact". -->
