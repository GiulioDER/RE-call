"""Classify a mutation run from the JUnit XML pytest wrote, never from an exit code.

pytest writes no `type` attribute on `<failure>`, only `message`, so a failure is matched on the
start of its message. Standard library only.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from enum import Enum


class Status(str, Enum):
    KILLED = "killed"
    SURVIVED = "survived"
    INCONCLUSIVE = "inconclusive"
    STALE = "stale"
    BROKEN_ON_BASE = "broken on base"


_PASSED = "passed"
_RESULT_TAGS = ("failure", "error", "skipped")
_MESSAGE_PREFIXES = {
    "assertion": ("assert ", "AssertionError"),
    "did-not-raise": ("Failed: DID NOT RAISE",),
}


def junit_key(node_id: str) -> tuple[str, str]:
    path, *rest = node_id.replace("\\", "/").split("::")
    if not rest:
        raise ValueError(f"{node_id} is not a node id: no :: separator")
    module = path.removesuffix(".py").replace("/", ".")
    *classes, name = rest
    return ".".join([module, *classes]), name


def _case_verdict(case: ET.Element) -> tuple[str, str]:
    """One testcase to (kind, message). An error or skip anywhere in it outranks a failure."""
    found = [(child.tag, child.get("message", "")) for child in case if child.tag in _RESULT_TAGS]
    for tag in ("error", "skipped", "failure"):
        for kind, message in found:
            if kind == tag:
                return kind, message
    return _PASSED, ""


def _verdicts(junit_xml: str) -> dict[tuple[str, str], tuple[str, str]]:
    """Map each testcase key to (kind, message), kind in passed, failure, error, skipped, duplicate."""
    verdicts: dict[tuple[str, str], tuple[str, str]] = {}
    for case in ET.fromstring(junit_xml).iter("testcase"):  # noqa: S314 (XML is pytest's own output and defusedxml is not stdlib)
        key = (case.get("classname", ""), case.get("name", ""))
        verdicts[key] = ("duplicate", "appears more than once") if key in verdicts else _case_verdict(case)
    return verdicts


def classify(junit_xml: str, nodes: tuple[str, ...], expect: str) -> tuple[Status, str]:
    if not nodes:
        return Status.INCONCLUSIVE, "no nodes were listed, so nothing was proven"
    prefixes = _MESSAGE_PREFIXES.get(expect)
    if prefixes is None:
        return Status.INCONCLUSIVE, f"unknown expect {expect!r}"
    try:
        verdicts = _verdicts(junit_xml)
        keys = [junit_key(node) for node in nodes]
    except (ET.ParseError, ValueError) as error:
        return Status.INCONCLUSIVE, f"JUnit XML did not parse or a node id is malformed: {error}"
    survivor = ""
    mismatch = ""
    for node, key in zip(nodes, keys):
        found = verdicts.get(key)
        if found is None:
            return Status.INCONCLUSIVE, f"{node} is missing from the JUnit XML"
        kind, message = found
        if kind in ("error", "skipped", "duplicate"):
            return Status.INCONCLUSIVE, f"{node} has a {kind} result: {message}"
        if kind == _PASSED:
            survivor = survivor or node
        elif not message.startswith(prefixes):
            mismatch = mismatch or f"{node} failed with a non {expect} failure: {message}"
    if survivor:
        return Status.SURVIVED, f"{survivor} passed under the mutation"
    if mismatch:
        return Status.INCONCLUSIVE, mismatch
    return Status.KILLED, f"every node failed with {expect}"


def baseline_green(junit_xml: str, nodes: tuple[str, ...]) -> tuple[bool, str]:
    if not nodes:
        return False, "no nodes were listed, so nothing was proven"
    try:
        verdicts = _verdicts(junit_xml)
        keys = [junit_key(node) for node in nodes]
    except (ET.ParseError, ValueError) as error:
        return False, f"JUnit XML did not parse or a node id is malformed: {error}"
    for node, key in zip(nodes, keys):
        found = verdicts.get(key)
        if found is None:
            return False, f"{node} is missing from the JUnit XML"
        if found[0] != _PASSED:
            return False, f"{node} did not pass: {found[0]} {found[1]}"
    return True, "every node passed"
