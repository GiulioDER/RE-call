# Repository gates and release

The checks CI runs on the repository itself.

## Reach it

Each gate is a command in the table in `AGENTS.md`, and a job in `.github/workflows/ci.yml`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python scripts/check_docs.py
python tools/feature_map.py --check
python scripts/check_comment_ratchet.py
python scripts/red_proof_ledger.py check
python -m pytest -q tests/test_public_tree*.py tests/test_comment_ratchet.py tests/test_citation_anchors.py tests/test_doc_citations.py tests/test_check_docs.py tests/test_feature_map.py tests/test_verify_recall.py tests/test_red_proof_*.py tests/test_prior_art_*.py tests/test_release_script.py tests/test_verify_release_tag.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- `python scripts/check_public_tree.py` needs the private deny list (`RECALL_PUBLIC_TREE_DENYLIST`), so it is not in the block.
