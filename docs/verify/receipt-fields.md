# Receipt evidence fields

Extract item fields with exact source positions from a reconciled receipt in trusted evidence.

## Reach it

Call `recall.receipt_fields.extract_receipt_fields` with the caller's existing evidence bundle.

## Drive it

Run from the checkout root. The test drives the public Python entry point.

```verify
python -m pytest -q tests/test_receipt_fields.py
```

## Evidence

The tests check exact character spans, the scope of the subtotal, and the trusted bundle requirement.

## Gotchas

- The caller can continue through its existing answer path when extraction returns `None`.
- Use the extractor for simple integer layouts. Decimal quantities and common abbreviated serving units make receipt names ambiguous.
