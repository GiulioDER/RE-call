# Redaction of a server account name and private host references in docs, 2026-12-03

**What happened.** Documentation committed between 2026-08 and 2026-09 named the maintainer's
private benchmark host by its alias and gave absolute paths under that host's account home
directory. The account name identifies another private project. `scripts/check_public_tree.py`
reported both, but `scripts/public_tree_baseline.json` had grandfathered every occurrence, so the
ratchet kept new ones out without removing the old ones.

**What changed.**

- In nine committed pre-registrations under `docs/preregistrations/`, 15 occurrences of the
  account's home directory now read `/home/<user>/`, the placeholder
  `docs/results/2026-09-18-aml-clean-reranker-ablation-decision.md` already used. Nothing else in
  those records changed: host aliases, commits, hashes, dates, line numbers and every measured
  value stay exactly as written. The frozen-record rule was set aside for this replacement only,
  by the maintainer's explicit decision.
- In ten other documents (reference docs, research notes, results and the archived
  changelog), the host alias is reworded as "the private benchmark host", "the indexing host" or
  "the hosted deployment", one remote command now reads `ssh <bench-host>`, and the one remaining
  account path uses the same placeholder.
- Every line count is unchanged, so `path:line` citations into these files still resolve.
- `scripts/public_tree_baseline.json` is lowered for each edited file, so neither name can return
  to them unreviewed.

**What it does not do.** Two identifiers keep the alias because renaming them is a code change: a
results directory name in `docs/AML_CODING_MULTI_VIEW_PLAN.md` and two test node IDs in
`docs/results/aml-graph-v1/RED_PROOF_RECEIPTS.md`. Committed pre-registrations still name the host
alias. Scripts, tests and benchmark fixtures outside `docs/` are not covered here. Git history still
holds the original text, and anything already fetched or forked is outside this repository's reach.
