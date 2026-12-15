"""Prove receipt extraction against the evidence contract."""

from dataclasses import replace

import pytest

from recall.evidence_contract import EvidenceBundle, EvidenceItem
from recall.receipt_fields import extract_receipt_fields, sum_receipt_item_totals


def _bundle(text: str, *other: str) -> EvidenceBundle:
    return EvidenceBundle(
        query="How much were the notebooks?",
        decision="answer",
        reason_code=None,
        decision_state="supported",
        calibrated=True,
        stale=False,
        embedding_profile="test",
        retrieval_profile="test",
        index_generation="generation",
        items=tuple(
            EvidenceItem(
                chunk_id=f"chunk-{index}", text=value, source=f"source-{index}", ordinal=0,
                indexed_at=None, valid_from=None, valid_until=None, cosine=0.8, confidence=0.9,
            )
            for index, value in enumerate((text, *other))
        ),
    )


def test_reconciled_receipt_keeps_original_spans() -> None:
    """Proof in red_proofs.toml#receipt-fields-offset-origin."""
    text = "\r\n2 Notebooks 40,000\r\n1 Pencil 3,500\r\nSUBTOTAL 43,500\r\nCash 50,000"
    receipt = extract_receipt_fields(_bundle(text, "Meeting notes"))
    assert receipt is not None
    notebooks, pencil = receipt.lines
    assert receipt.chunk_id == "chunk-0"
    assert notebooks.name.quote(text) == "Notebooks"
    assert notebooks.quantity is not None
    assert notebooks.quantity.value == 2
    assert notebooks.quantity.quote(text) == "2"
    assert pencil.line_total.quote(text) == "3,500"
    assert receipt.subtotal.quote(text) == "43,500"
    assert receipt.subtotal.value == 43500


def test_reconciliation_requires_the_complete_item_amounts() -> None:
    """Proof in red_proofs.toml#receipt-fields-reconciliation."""
    assert extract_receipt_fields(_bundle("Tea 3000\nBread 2000\nTOTAL 6000")) is None


def test_trust_degradation_rejects_a_balanced_receipt() -> None:
    """Proof in red_proofs.toml#receipt-fields-trusted-bundle."""
    bundle = _bundle("Tea 3000\nBread 2000\nTOTAL 5000")
    assert extract_receipt_fields(replace(bundle, trust_state="degraded")) is None


def test_multiple_receipts_have_no_implicit_scope() -> None:
    """Proof in red_proofs.toml#receipt-fields-single-receipt-scope."""
    bundle = _bundle("Tea 3000\nTOTAL 3000", "Bread 2000\nTOTAL 2000")
    assert extract_receipt_fields(bundle) is None


def test_item_after_subtotal_leaves_scope_ambiguous() -> None:
    """Proof in red_proofs.toml#receipt-fields-trailing-item."""
    bundle = _bundle("Tea 3000\nSUBTOTAL 3000\nBread 2000\nTOTAL 5000")
    assert extract_receipt_fields(bundle) is None


def test_footer_prefix_cannot_hide_a_trailing_item() -> None:
    """Proof in red_proofs.toml#receipt-fields-footer-amount."""
    bundle = _bundle("Tea 3000\nSUBTOTAL 3000\nCash Gift Card 2000")
    assert extract_receipt_fields(bundle) is None


@pytest.mark.parametrize("label", [
    "GST", "VAT", "Sales VAT", "PPN", "Pajak", "Taxes", "State Tax", "Service", "Svc Chg", "Tip", "Delivery",
    "Booking Fee",
])
def test_charge_before_the_total_is_not_an_item(label: str) -> None:
    """Proof in red_proofs.toml#receipt-fields-charge-row."""
    bundle = _bundle(f"Tea 3000\n{label} 300\nTOTAL 3300")
    assert sum_receipt_item_totals(bundle, source="source-0") is None


def test_item_names_containing_charge_letters_stay_items() -> None:
    """Proof in red_proofs.toml#receipt-fields-charge-word-boundary."""
    bundle = _bundle("Tiptree Jam 3000\nCoffee 2000\nTakeAway Charge 500\nTOTAL 5500")
    result = sum_receipt_item_totals(bundle, source="source-0")
    assert result is not None
    assert result.value == 5500


def test_incoherent_quantity_layout_refuses_the_receipt() -> None:
    """Proof in red_proofs.toml#receipt-fields-quantity-layout."""
    bundle = _bundle("2x Notebooks 40000\nPencil 3500\nTOTAL 43500")
    assert extract_receipt_fields(bundle) is None


def test_decimal_quantity_cannot_become_part_of_the_item_name() -> None:
    """Proof in red_proofs.toml#receipt-fields-lexical-item-name."""
    bundle = _bundle("1.0 Tea 3000\n2.0 Bread 2000\nTOTAL 5000")
    assert extract_receipt_fields(bundle) is None


@pytest.mark.parametrize("quantity", ["1.5x", "100x"])
def test_unsupported_marked_quantity_cannot_become_part_of_the_item_name(quantity: str) -> None:
    """Proof in red_proofs.toml#receipt-fields-marked-quantity."""
    bundle = _bundle(f"{quantity} Tea 3000\nTOTAL 3000")
    assert extract_receipt_fields(bundle) is None


def test_serving_unit_cannot_become_part_of_the_item_name() -> None:
    """Proof in red_proofs.toml#receipt-fields-serving-unit."""
    bundle = _bundle("1 Gls Tea 3000\n2 Btl Juice 2000\nTOTAL 5000")
    assert extract_receipt_fields(bundle) is None


def test_verified_source_can_select_one_receipt_from_several() -> None:
    """Proof in red_proofs.toml#receipt-fields-before-parsing-source-scope."""
    bundle = _bundle("Tea 3000\nTOTAL 3000", "Bread 2000\nTOTAL 2000")
    receipt = extract_receipt_fields(bundle, source="source-1")
    assert receipt is not None
    assert receipt.chunk_id == "chunk-1"
    assert receipt.lines[0].name.value == "Bread"


def test_missing_source_cannot_use_another_receipt() -> None:
    """Proof in red_proofs.toml#receipt-fields-before-parsing-source-scope."""
    bundle = _bundle("Tea 3000\nTOTAL 3000")
    assert extract_receipt_fields(bundle, source="source") is None


@pytest.mark.parametrize("text", [
    "01110000 Tea 3000\n[04100000 Bread 2000\nTOTAL 5000",
    "Tea 3,000 1 3,000\nBread 1,000 2 2,000\nTOTAL 5,000",
], ids=["sku", "unit-price"])
def test_unresolved_numeric_column_cannot_become_part_of_the_item_name(text: str) -> None:
    """Proof in red_proofs.toml#receipt-fields-lexical-item-name."""
    assert extract_receipt_fields(_bundle(text)) is None


def test_whole_receipt_sum_keeps_each_printed_line() -> None:
    """Proof in red_proofs.toml#receipt-fields-sum-keeps-repeated-amounts."""
    text = "Tea 1,000\nTea 1,000\nBread 4,000\nTOTAL 6,000"
    bundle = _bundle("Tea 3000\nTOTAL 3000", text)
    result = sum_receipt_item_totals(bundle, source="source-1")
    assert result is not None
    assert result.value == 6000
    assert [field.quote(text) for field in result.operands] == ["1,000", "1,000", "4,000"]
    assert {field.chunk_id for field in result.operands} == {"chunk-1"}


def test_whole_receipt_sum_requires_a_source_even_for_one_receipt() -> None:
    """Proof in red_proofs.toml#receipt-fields-sum-requires-explicit-source."""
    bundle = _bundle("Tea 3000\nTOTAL 3000")
    assert sum_receipt_item_totals(bundle, source=None) is None


def test_whole_receipt_sum_refuses_multiple_items_from_one_source() -> None:
    """Proof in red_proofs.toml#receipt-fields-sum-requires-one-item."""
    bundle = _bundle("Tea 3000\nTOTAL 3000", "Bread 2000")
    partial, remainder = bundle.items
    bundle = replace(bundle, items=(partial, replace(remainder, source=partial.source)))
    assert sum_receipt_item_totals(bundle, source=partial.source) is None


def test_whole_receipt_sum_preserves_the_evidence_trust_gate() -> None:
    """Proof in red_proofs.toml#receipt-fields-trusted-bundle."""
    bundle = _bundle("Tea 3000\nTOTAL 3000")
    degraded = replace(bundle, trust_state="degraded")
    assert sum_receipt_item_totals(degraded, source="source-0") is None
