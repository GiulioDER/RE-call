# Receipt evidence fields

Extract item fields with exact source positions from a reconciled receipt in trusted evidence.

## Reach it

Call `recall.receipt_fields.extract_receipt_fields` with the caller's existing evidence bundle.
Pass `source` when the caller can verify the exact canonical source shown on its evidence items.
Call `recall.receipt_fields.sum_receipt_item_totals` for an explicit whole-receipt sum with a
verified canonical source. Each printed item line contributes its own operand span.

## Drive it

Run from the checkout root. The test drives the public Python entry point.

```verify
python -m pytest -q tests/test_receipt_fields.py
```

## Evidence

The tests check exact character spans, the scope of the subtotal, and the trusted bundle requirement.

## Gotchas

- The caller can continue through its existing answer path when extraction returns `None`.
- Use the extractor for simple integer layouts. An additional numeric column, decimal quantities, and common abbreviated serving units make receipt names ambiguous.
