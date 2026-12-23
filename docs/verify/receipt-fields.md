# Receipt evidence fields

Extract item fields with exact source positions from a reconciled receipt in trusted evidence.

## Reach it

Call `recall.receipt_fields.extract_receipt_fields` with the caller's existing evidence bundle.
Pass `source` when the caller can verify the exact canonical source shown on its evidence items.
Call `recall.receipt_fields.sum_receipt_item_totals` for an explicit whole-receipt sum with a
verified canonical source that fits in one evidence item. Each printed item line contributes
its own operand span.
For MCP, enable `RECALL_MCP_RECEIPT_SUM` on a dedicated server and include
`recall_sum_receipt_items` in the tool surface. Supply the verified source and
`scope="whole_receipt"`.

## Drive it

Run from the checkout root. The test drives the public Python entry point.

```verify
python -m pytest -q tests/test_receipt_fields.py tests/test_caller_model_tools.py -k receipt
```

### Shadow configuration

On a dedicated server, set `RECALL_MCP_RECEIPT_SUM=1` and
`RECALL_MCP_TOOLS="search recall_sum_receipt_items"`. Route only requests with
a caller-supplied receipt source and explicit whole-receipt scope to the tool.
During shadow evaluation, serve the normal reader's answer and compare the
calculated value and operand spans. Measure source coverage, fallback,
exact numeric accuracy, and end-to-end p95. Remove the receipt-sum setting
to disable the tool and restart the server to apply the change.

## Evidence

The tests check exact character spans, the scope of the subtotal, and the trusted bundle requirement.
The MCP checks cover opt-in registration, read authorization, and fallback when a source has
multiple chunks. The evidence and completeness checks share a read snapshot, including when
erasure commits during the checks. The decision ledger records the search after that snapshot
closes.

## Gotchas

- The caller can continue through its existing answer path when extraction returns `None`.
- Use the extractor for simple integer layouts. An additional numeric column, decimal quantities, and common abbreviated serving units make receipt names ambiguous.
- A recognized tax, service, tip, delivery or fee row before the total makes the receipt ineligible. An unrecognized charge label is counted as an item line, so audit operand names during shadow evaluation.
- Rows after the subtotal must be recognized footer labels with integer amounts.
