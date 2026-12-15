"""Extract reconciled receipt fields from one trusted evidence chunk."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from recall.evidence_contract import EvidenceBundle, EvidenceItem

ReceiptFieldRole = Literal["name", "quantity", "line_total", "subtotal"]

_AMOUNT = r"(?:[0-9]{1,3}(?:\.[0-9]{3}){1,3}|[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,12})"
_ROW = re.compile(r"[ \t]*(?P<label>\S(?:.*?\S)?)[ \t]+(?P<amount>" + _AMOUNT + r")[ \t]*")
_SUBTOTAL = re.compile(
    r"[ \t]*(?:sub[ \t_-]*total|subttl|total)[ \t:=]+(?P<amount>" + _AMOUNT + r")[ \t]*",
    re.IGNORECASE,
)
_FOOTER_ROW = re.compile(
    r"\s*(?:total|subtotal|sub[ _-]+total|subttl|tax|pb-?1|discount|rounding|cash|change|"
    r"card payment|amount due|paid|service charge|items?)\b",
    re.IGNORECASE,
)
_CHARGE_LABEL = re.compile(
    r"\b(?:tax(?:es)?|vat|[chips]?gst|hst|sst|ppn|pajak|phr|iva|tva|mwst|service|svc|tips?|gratuity|"
    r"delivery|shipping|surcharge|fees?)\b",
    re.IGNORECASE,
)
_FOOTER_VALUE = re.compile(r"[ \t:=]+" + _AMOUNT + r"[ \t]*")
_QUANTITY = re.compile(r"(?P<qty>[1-9][0-9]?)[ \t]*[x×][ \t]+(?P<name>\S.*)", re.IGNORECASE)
_MARKED_QUANTITY = re.compile(r"[0-9]+(?:[.,][0-9]+)*[ \t]*[x×][ \t]+", re.IGNORECASE)
_LEADING_QUANTITY = re.compile(r"(?P<qty>[1-9][0-9]?)[ \t]+(?P<name>\S.*)")
_TRAILING_QUANTITY = re.compile(r"(?P<name>\S(?:.*?\S)?)[ \t]+(?P<qty>[1-9][0-9]?)")
_SERVING_UNIT = re.compile(r"[1-9][0-9]?[ \t]+(?:prs|pot|gls|btl)[ \t]+", re.IGNORECASE)
_NUMERIC_COLUMN = re.compile(r"[^\w]*[0-9]+(?:[.,:/-][0-9]+)*[^\w]*")


@dataclass(frozen=True)
class ReceiptField:
    """A value and its character interval within the original evidence chunk."""

    field_id: str
    chunk_id: str
    role: ReceiptFieldRole
    value: str | int
    start: int
    end: int

    def quote(self, text: str) -> str:
        """Return the exact source text for this field."""
        return text[self.start:self.end]


@dataclass(frozen=True)
class ReceiptLine:
    name: ReceiptField
    line_total: ReceiptField
    quantity: ReceiptField | None


@dataclass(frozen=True)
class ReceiptFields:
    """One reconciled set of item lines in the receipt's printed integer units."""

    chunk_id: str
    lines: tuple[ReceiptLine, ...]
    subtotal: ReceiptField


@dataclass(frozen=True)
class ReceiptItemSum:
    """The sum in printed integer units and the source fields used to compute it."""

    value: int
    operands: tuple[ReceiptField, ...]


def _integer(value: str) -> int:
    return int(value.replace(",", "").replace(".", ""))


def _field(
    item: EvidenceItem,
    field_id: str,
    role: ReceiptFieldRole,
    value: str | int,
    start: int,
    end: int,
) -> ReceiptField:
    return ReceiptField(field_id, item.chunk_id, role, value, start, end)


def _quantity_layout(
    labels: list[tuple[str, int]],
) -> list[re.Match[str]] | None:
    texts = [label for label, _offset in labels]
    explicit = [_QUANTITY.fullmatch(label) for label in texts]
    if all(match is not None for match in explicit):
        return [match for match in explicit if match is not None]
    matches = [
        [pattern.fullmatch(label) for label in texts]
        for pattern in (_LEADING_QUANTITY, _TRAILING_QUANTITY)
    ]
    complete = [
        [match for match in candidates if match is not None]
        for candidates in matches
        if all(match is not None for match in candidates)
    ]
    if len(complete) != 1 or len(labels) < 2:
        return None
    return complete[0]


def _parse_receipt(item: EvidenceItem) -> ReceiptFields | None:
    labels: list[tuple[str, int]] = []
    amounts: list[ReceiptField] = []
    subtotal = None
    offset = 0
    for line in item.text.splitlines(keepends=True):
        text = line.rstrip("\r\n")
        start = offset
        offset += len(line)
        if not text.strip():
            continue
        if subtotal is not None:
            footer = _FOOTER_ROW.match(text)
            if footer is None or _FOOTER_VALUE.fullmatch(text, footer.end()) is None:
                return None
            continue
        total_match = _SUBTOTAL.fullmatch(text)
        if total_match is not None:
            amount = _integer(total_match["amount"])
            left, right = total_match.span("amount")
            subtotal = _field(item, "subtotal", "subtotal", amount, start + left, start + right)
            continue
        row = _ROW.fullmatch(text)
        if row is None or _FOOTER_ROW.match(text) is not None:
            return None
        name, amount = row["label"], _integer(row["amount"])
        if not any(char.isalpha() for char in name):
            return None
        if _CHARGE_LABEL.search(name):
            return None
        if _SERVING_UNIT.match(name):
            return None
        if _MARKED_QUANTITY.match(name) and _QUANTITY.fullmatch(name) is None:
            return None
        labels.append((name, start + row.start("label")))
        left, right = row.span("amount")
        amounts.append(_field(item, f"line{len(labels)}_total", "line_total", amount, start + left, start + right))
    if subtotal is None or not amounts or subtotal.value == 0 or sum(int(field.value) for field in amounts) != subtotal.value:
        return None
    layout = _quantity_layout(labels)
    if layout is None and any(
        any(pattern.fullmatch(label) for pattern in (_QUANTITY, _LEADING_QUANTITY, _TRAILING_QUANTITY))
        for label, _ in labels
    ):
        return None
    lines = []
    for index, ((label, start), line_total) in enumerate(zip(labels, amounts, strict=True)):
        line_id = f"line{index + 1}"
        left, right = 0, len(label)
        quantity = None
        if layout is not None:
            match = layout[index]
            left, right = match.span("name")
            quantity = _field(item, f"{line_id}_quantity", "quantity", int(match["qty"]),
                              start + match.start("qty"), start + match.end("qty"))
        item_name = label[left:right]
        if any(_NUMERIC_COLUMN.fullmatch(word) for word in item_name.split()):
            return None
        name_field = _field(item, f"{line_id}_name", "name", item_name, start + left, start + right)
        lines.append(ReceiptLine(name_field, line_total, quantity))
    return ReceiptFields(item.chunk_id, tuple(lines), subtotal)


def extract_receipt_fields(bundle: EvidenceBundle, *, source: str | None = None) -> ReceiptFields | None:
    """Return one reconciled receipt when the caller provides current trusted evidence.

    This format uses printed integer line amounts and a positive terminal subtotal or total.
    Grouped thousands separators are interpreted as integer grouping. Quantity is recognized
    from explicit multiplication markers or a consistent position across multiple rows.
    Names with an unresolved numeric column, visible decimal quantities, and recognized
    serving-unit layouts are ineligible, as is a tax, service, tip, delivery or fee row
    printed before the total. Pass a caller-verified canonical source to
    limit extraction to matching evidence items before parsing.
    Character offsets refer to the unchanged text of the cited evidence item.
    """
    if (
        bundle.decision != "answer"
        or bundle.trust_state != "trusted"
        or not bundle.calibrated
        or bundle.stale
        or bundle.failure_code is not None
        or not bundle.index_generation
    ):
        return None
    scoped_items = (item for item in bundle.items if source is None or item.source == source)
    receipts = [receipt for item in scoped_items
                if item.verdict == "ok" and (receipt := _parse_receipt(item)) is not None]
    if len(receipts) != 1:
        return None
    return receipts[0]


def sum_receipt_item_totals(bundle: EvidenceBundle, *, source: str | None) -> ReceiptItemSum | None:
    """Sum every item line when the caller requests a whole receipt and verifies its source."""
    if not source:
        return None
    if sum(item.source == source for item in bundle.items) > 1:
        return None
    receipt = extract_receipt_fields(bundle, source=source)
    if receipt is None:
        return None
    operands = tuple(line.line_total for line in receipt.lines)
    return ReceiptItemSum(sum(int(field.value) for field in operands), operands)
