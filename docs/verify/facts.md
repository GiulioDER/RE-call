# Fact ledger and provenance controller

The fact ledger: provenance, what is in force now, stated and declared keys.

## Reach it

Run `recall provenance --help`, or call `recall_current_facts` over MCP.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli provenance --help >/dev/null
python -m pytest -q tests/test_provenance_regressions.py tests/test_declared_keys_cca_regressions.py tests/test_provenance_controller_hunt_cca.py
python -m pytest -q tests/test_provenance_listing_hunt_cca.py
python -m pytest -q tests/test_provenance_controller.py::test_sqlite_materialization_outboxes_reject_persisted_event_id_collisions tests/test_fact_supersession_windows.py::test_sqlite_ledger_reloads_only_for_external_commits tests/test_provenance_cards.py::test_put_cards_batches_inserts_and_preserves_identity_checks
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

The [raw strict Lite MCP responses](../results/lite-current-facts-freshness/mcp-raw.json) were
captured over stdio on December 20, 2026 UTC, using local hashing and a disposable SQLite
store. The plain and assistant views first returned `tea` from `decision.md`. The memo
was then edited to state `coffee`. With the writer lane held during startup refresh, both
views refused with `LITE_REFRESH_NOT_READY` and returned no facts. After the lane was
released, each server returned `coffee` from the same memo without a manual refresh.

Run the matching regression cases with:

```bash
python -m pytest -q tests/test_lite_auto_refresh_mcp.py::test_strict_current_facts_refuses_while_startup_refresh_is_pending
```

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
