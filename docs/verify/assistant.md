# Assistant memory surface

One fact per memo, remembered and forgotten by memo id, on a lite store.

## Reach it

An assistant calls `recall_remember` and `recall_forget_memo` over MCP. `recall_remember` takes an
optional `scope`, which the next `recall_search` returns on the memo's hit as `rule_scope`.
A scope that opens with an exception, such as "Except when X", is refused with the form to use.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_assistant_surface.py
python -m pytest -q tests/test_assistant_exact_addresses.py -k "letter_case or drives_current_folder or a_refusal_prints"
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- On PostgreSQL a remembered `scope` reaches search only after the next build of the corpus, like the
  memo itself. The block covers the lite store; `tests/test_assistant_postgres.py` covers that route and
  needs the checkout's own database.
