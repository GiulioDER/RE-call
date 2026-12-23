# Contributing

RE-call is a solo-maintained, pre-1.0 project. Contributions are welcome, but keep the register the
README uses: direct, technical, no marketing — a claim you can't measure is a claim you shouldn't
make.

## Set up

```bash
git clone https://github.com/GiulioDER/RE-call.git
cd RE-call
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

`.[dev]` installs the engine plus `pytest`, `pytest-timeout`, `ruff`, and `mcp` — enough to run the
suite and the linter. Optional extras (`fastembed`, `voyage`, `rerank`, `eval`, `pool`)
layer in as needed; see `pyproject.toml` for what each unlocks.

## Run the test suite — needs a real pgvector database

**The tests hit a real PostgreSQL + pgvector instance. There is no mock DB.** Bring one up with
Docker before running `pytest`:

```bash
eval "$(scripts/session-db.sh up)"   # the eval is required, see below
pytest -v                            # or: make test
scripts/session-db.sh down           # or: make db-down
```

`scripts/session-db.sh up` starts a container scoped to *this* checkout, on its own port, and
prints the `RECALL_TEST_DSN` to export. `down` removes that container and only that one.

**Run it through `eval`, not `make db-up`.** `make` cannot export into your shell, so `make db-up`
starts the container and the DSN goes nowhere. That combination used to be harmless because the
suite had a default; now it means every DB test skips and pytest still exits 0, which is a green
run that tested nothing. `make test` refuses to start without `RECALL_TEST_DSN` for that reason.

**There is no default DSN.** `tests/conftest.py` reads `RECALL_TEST_DSN` and, when it is unset,
skips every DB test with a message saying so. It used to fall back to the shared dev container on
port 5432, and that fallback is exactly what made concurrent checkouts drop each other's tables
mid-run: **the suite `DROP TABLE`s.** The failures that came back described the other run's timing
rather than anything about the code, which is an expensive way to learn that a default was wrong.

Two further refusals, both at import time, because neither is recoverable from a test report: the
suite will not run if `RECALL_TEST_DSN` is the same as `RECALL_DSN`, or if it points at a non-local
host without `RECALL_ALLOW_REMOTE_TEST_DB=1`.

Within a run, each test gets its own uuid-named table via the `make_store` / `cli_table` fixtures
and cleans it up on teardown, so nothing you own is at risk from a normal `pytest` against a
container you started.

Tests that need an optional extra (the real-model `rerank` cases, the one Voyage test)
self-skip when the extra or its API key isn't present. That's why CI's test job, which installs
only the locked `dev` and `documents` extras from `uv.lock`, still passes without every extra.
If you're touching one of those paths, install the relevant extra locally so your change is
actually exercised, not skipped.

## Broad exception policy

Every shipped `except Exception` handler carries a `BROAD-CATCH` marker with one of four meanings:
`fail-open`, `fail-closed`, `cleanup-only`, or `error-translation`. The marker is part of the
handler line so the policy is visible during review and cannot drift in a separate registry.

```bash
python scripts/check_broad_exception_intent.py   # or: make broad-exception-intent
```

Add the marker before merging a new broad catch. If the handler's behavior changes, update the
classification and its tests in the same change. A broad catch without a marker fails the
architecture CI job.

## Optional import profiles

The optional import checker is run in independent CI environments. Each environment installs one
of the declared profiles, imports the modules that profile promises, and then exits. The
`llamaindex` profile is a deliberate compatibility marker, so its check verifies the guarded
adapter error when the host framework is not installed.

```bash
python scripts/check_optional_imports.py --profile core
python scripts/check_optional_imports.py --profile fastembed
python scripts/check_optional_imports.py --profile mcp
python scripts/check_optional_imports.py --profile agent
python scripts/check_optional_imports.py --profile desktop
python scripts/check_optional_imports.py --profile langchain
python scripts/check_optional_imports.py --profile llamaindex
python scripts/check_optional_imports.py --all
```

## Lint

```bash
ruff check .        # or: make lint
```

CI runs this as a hard gate (`ci.yml`'s `test` job). Line length is 100 (`pyproject.toml`
`[tool.ruff]`), target `py311`.

### Formatting is deliberately UNENFORCED — do not run `ruff format`

`ruff check` is this project's only style gate. There is no `[tool.ruff.format]` section, no
`format` target in the `Makefile`, and no CI job that runs the formatter. **That is a decision, not
an oversight**, and it is recorded here because two sessions in a row found the tool installed,
failing, and asked by nothing — a state that reads as a broken gate rather than as an absent one.

`ruff format --check .` currently reports that most of the tree would be reformatted. Adopting the
formatter now would rewrite hundreds of files in a single diff, which would bury whatever change it
rode in with and would rewrite the blame of a codebase whose review history is load-bearing (this
repository's own documents cite commits as evidence). The cost is real and the benefit is style
only, so the answer is "not now", explicitly.

Two consequences to accept rather than work around:

* **Do not run `ruff format` to "fix" a file you touched.** A partial reformat is worse than none:
  it makes the next real diff unreadable and spreads the decision one file at a time, which is how
  an unenforced gate turns into a half-enforced one.
* **A `ruff format --check` failure is not a red build.** Nothing in `ci.yml` runs it. If you want
  it enforced, that is a deliberate change: add the CI job and the tree-wide reformat in one PR of
  their own, with no other content.

## Keep `uv.lock` in sync

CI's `audit` job runs `uv lock --check` before scanning dependencies with `pip-audit` — a drifted
lockfile means the audit is scanning stale versions, so it's a hard failure, not a warning. If you
change a dependency in `pyproject.toml`, regenerate the lock before you push:

```bash
uv lock
```

Commit the updated `uv.lock` alongside the `pyproject.toml` change.

The required branch protection check is `Merge gate (complete suite, coverage, audit)`. It depends
on the complete test suite, the 85 percent coverage floor, the minimum dependency matrix, type
checking, the database and infrastructure contracts, and the dependency audit. Do not replace it
with the targeted `audit` job or the targeted audit subset. A pull request is mergeable only when
the complete gate succeeds.

### Reproducing the CVE scan locally

The `audit` job's second half scans the resolved dependency set. To run the same check before you
push:

```bash
uv export --all-extras --no-emit-project --format requirements-txt -o requirements.lock.txt
```

```bash
python scripts/check_requirements_hashes.py requirements.lock.txt
```

```bash
uvx pip-audit --requirement requirements.lock.txt --no-deps
```

That last command also reports what CI accepts: the advisories named by `--ignore-vuln` in the
`audit` job of `.github/workflows/ci.yml`, each with its reason there, and any pillow advisory whose
fixed releases fastembed forbids. To see which pillow advisories fall in that second group, and why,
run the script the job runs; it prints its decision for each advisory and the `--ignore-vuln`
arguments it would pass:

```bash
uv run --no-project --with packaging==26.2 python scripts/capped_audit_ignores.py requirements.lock.txt --cap pillow:fastembed
```

`requirements.lock.txt` is gitignored: it is a throwaway on the CI runner, and a committed copy
would be a second, silently drifting source of truth beside `uv.lock`.

Lockfile coverage is the resolved union of every optional extra, exported with `--all-extras`.
Every exported distribution must be an exact `==` pin and must carry one or more SHA256 artifact
hashes. The checker enforces that shape before `pip-audit`; `pip-audit --no-deps` then scans those
exact exported versions without resolving a second dependency graph. A missing hash, an unpinned
entry, or an empty export fails the audit job.

Run `uv lock --check` **before** the export, not after. The export omits `--frozen`, so it re-resolves
from `pyproject.toml` and will **update `uv.lock` if the lock is out of date**; when the lock is
already current it leaves the file byte-identical (measured: same SHA256 and size before and after).
That conditional write is the whole point of the ordering, because it means a check run afterwards
can inspect a lock the export has just repaired and pass while the drift is still committed. CI hit
exactly that and its `audit` job is ordered to prevent it.

## Run the evaluation harness (optional, for retrieval/trust-layer changes)

```bash
make eval                                                     # ablations + trust + near-miss
python -m recall.eval.scale --embedder hashing --filler 50000  # scale + latency
```

`make eval` needs a Postgres, but **not** the suite's one: it reads `RECALL_DSN`, whereas the suite
reads `RECALL_TEST_DSN` and has no default at all. Point `RECALL_DSN` at a database you are content
to write to, which can be the shared `docker compose up -d` container. It runs key-free with the local
`fastembed` embedder; it adds a Voyage row only if `VOYAGE_API_KEY` is set. It writes
`results/RESULTS.md` and charts — if your change touches retrieval, trust verdicts, or calibration,
re-run it and look at whether the numbers moved before claiming they didn't.

## License and the Contributor License Agreement

RE-call is open source under the AGPL-3.0 and is also offered under a commercial license (see
[COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)). Contributions are accepted under the
[Contributor License Agreement](CLA.md): you keep the copyright in your work and grant the
maintainer the right to distribute it under both licenses. Agree once, by putting this sentence in
the description of your first pull request or in a comment on it:

> I have read CLA.md and I agree to its terms for this and my future contributions to RE-call.

A pull request from a contributor who has not agreed is not merged. If any part of a contribution
is not your own work, say so in the pull request and name its source and license.

## How a pull request is reviewed

RE-call has one maintainer, so most changes have no independent human reviewer. The maintainer runs
AI audits instead, and these rules put that work where a reader can check it. They add to the merge
gate and replace none of it. They apply to pull requests opened from 2026-12-24.

**A risky change** touches authentication or authorization, tenant isolation, credentials, erasure,
what counts as trusted evidence, stored data formats, or a migration. When in doubt, it is risky.

1. **Audit results are posted on the pull request.** The comment names the commit that was audited
   and lists what was found, what was fixed, and what was rejected or postponed, with the reason. It
   begins "AI audit, run by the maintainer". An AI audit is never described as an independent or
   human review.
2. **A risky change is also reviewed by a different model** from the one that wrote it. The review
   names the model and the commit, and every finding gets an answer on the pull request. If the code
   changes after the review, the new part is reviewed before the merge.
3. **A risky change stays open for at least 24 hours**, starting as a draft before its audit. There
   are two exceptions, and the pull request says which one applies: the fixes from a completed audit
   run, which were audited before the pull request was opened, and an urgent security fix. Other
   changes may merge as soon as the merge gate and any audit are finished.
4. **Changes are kept small enough to read.** Aim for under 500 changed lines, not counting tests and
   generated files. A larger pull request says why it was not split.

Do not post details of a vulnerability that is not fixed in a release yet. The comment says that a
security finding was withheld, and the details follow once the fix is released. Reports go through
[SECURITY.md](SECURITY.md).

A review from a person outside the project is welcome on any pull request, and most useful on a
risky one.

## Before opening a PR

- `ruff check .`, `pytest -v` and `python scripts/check` pass locally. The last command checks
  the feature map, documents, comments and red proof ledger, and checks the import graph when
  `grimp` is installed. It rewrites the generated maps for the checks it runs.
- `uv lock --check` passes if you touched dependencies (or you ran `uv lock` and committed the
  result).
- New behaviour has a test that would fail without the change. Prove that red state against the
  pre-fix implementation or a deliberate plausible mutation of the production code, and require
  an assertion failure. `ImportError`, collection, fixture setup, timeout, network, or an
  uncollected test does not count. Restore the implementation, run the exact test green, and record
  the test node ID, baseline or mutation, targeted production symbol, and failure reason. Record
  only a failure you saw; if you could not run the test red, say so in the pull request. See
  `docs/ENGINEERING.md` for what a *good* regression test in this repo looks like.
- Record that red proof as a row in `tests/red_proofs.toml` and cite it from the test docstring as
  `red_proofs.toml#<id>`. `scripts/check` validates the row, and CI's `red-proofs` job applies its
  mutation on the pull request and requires every test it names to fail. A proof that no row can express stays prose in the docstring and raises that file's count in
  `scripts/red_proof_prose_baseline.json`; argue the reason in the PR. A flaky row is fixed in its
  test, never retried.
- `changelog.d/` has a new file holding the changelog entry (its README gives the format), and the
  live document that describes the changed behavior is updated in the same PR; `AGENTS.md` lists
  the standard and the gates.
- If a published claim changes because of your PR — a number moves, a caveat needs updating —
  update it in the same PR. A stale published number is the failure mode this project exists to
  catch; don't reintroduce it in its own docs. The claims live in `README.md`,
  `docs/EVIDENCE.md` (the claims table and the withdrawn list), `docs/PRODUCTION.md` (the posture
  table and the stated limits), `docs/PRIOR_ART.md`, `docs/ENGINEERING.md`, `results/FINDINGS.md`
  and `docs/WRITEUP.md`. `benchmarks/claim_gate.py`'s `GATED_DOCS` is the authoritative list of
  the ones a test will hold you to.
- Commit messages describe *why*, not just *what* — see `git log` for the house style
  (`type(scope): what changed — the reason`, and `fix: N audit fixes from CCA` for batched
  audit-driven fixes).

## Reporting bugs / requesting features

Use the issue templates — they ask for the PostgreSQL/pgvector version, which embedder, and (for a
retrieval bug) the query plus the returned verdict/confidence, because "search returned the wrong
thing" is nearly unactionable without that.

## Security issues

Do not open a public issue for a security concern — see [SECURITY.md](SECURITY.md) for private
reporting via GitHub Security Advisories.
