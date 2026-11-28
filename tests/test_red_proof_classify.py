"""A mutation run is classified from JUnit XML, never from an exit code.

pytest writes no `type` attribute on `<failure>`, only `message`, so the classifier reads the message.
The fixtures below follow the shape pytest 9.1.1 writes.

Red proof, recorded 2026-11-28 (before the ledger exists, so recorded here):
`tests/test_red_proof_classify.py::test_an_error_element_is_inconclusive`, mutation: in
`scripts.red_proof.classify.classify` the `<error>` branch of the per node verdict was made to count
as a matching failure, so a run whose node errored on setup came back KILLED. The test failed in its
assertion (`Status.KILLED == Status.INCONCLUSIVE`). Restored, it passes.

Fix round 1, recorded 2026-11-28: each test below failed in its assertion (`Status` mismatch, or the
reason text for the separator test) under one mutation of `scripts.red_proof.classify`, then passed
restored.
`test_a_duplicate_testcase_in_either_order_is_inconclusive[True]`: `_verdicts` last duplicate wins.
`test_a_failure_plus_teardown_error_in_one_testcase_is_inconclusive`: `_case_verdict` priority put
failure before error. `test_all_nodes_failing_with_assertion_error_is_killed`: `"assert "` dropped from
`_MESSAGE_PREFIXES`. `test_an_assertion_with_a_message_is_killed`: `"AssertionError"` dropped.
`test_assert_prefix_needs_its_trailing_space`: `"assert "` became `"assert"`.
`test_did_not_raise_needs_failed_with_that_message`: did-not-raise prefix changed to another text.
`test_an_assertion_is_not_a_did_not_raise`: did-not-raise prefix became `""`.
`test_a_failure_of_another_type_is_inconclusive`: the `startswith(prefixes)` mismatch branch disabled.
`test_an_unknown_expect_is_inconclusive_and_never_raises`: unknown expect fell back to `"assert "`.
`test_a_node_id_without_a_separator_is_inconclusive_and_never_raises`: the `not rest` check in
`junit_key` removed (the reason no longer names the node).

Fix round 2, recorded 2026-11-28, same method:
`test_a_duplicate_testcase_in_either_order_is_inconclusive[False]`: `_verdicts` first duplicate wins,
`assert KILLED is INCONCLUSIVE`. `test_an_empty_node_list_is_never_killed`: the `not nodes` guard
removed from `classify`, `assert KILLED is INCONCLUSIVE`. `test_an_empty_node_list_is_never_baseline_green`:
the guard removed from `baseline_green`, `assert True is False`.
`test_a_node_id_without_a_separator_is_inconclusive_and_never_raises`: `ValueError` removed from the
except tuple of `classify`, the test fails with `ValueError: tests/test_x.py is not a node id` raised
out of `classify` (the never raises property itself).
"""

from __future__ import annotations

import pytest

from scripts.red_proof.classify import Status, baseline_green, classify, junit_key


def suite(*cases: str) -> str:
    return f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{"".join(cases)}</testsuite></testsuites>'


def case(classname: str, name: str, child: str = "") -> str:
    return f'<testcase classname="{classname}" name="{name}">{child}</testcase>'


def failure(message: str) -> str:
    return f'<failure message="{message}">body</failure>'


NODE = "tests/test_x.py::test_a"
CASE = ("tests.test_x", "test_a")


def one(child: str) -> str:
    return suite(case(*CASE, child))


def test_all_nodes_failing_with_assertion_error_is_killed():
    xml = suite(
        case("tests.test_x", "test_a", failure("assert 1 == 2")),
        case("tests.test_x", "test_b", failure("AssertionError")),
    )
    status, _ = classify(xml, ("tests/test_x.py::test_a", "tests/test_x.py::test_b"), "assertion")
    assert status is Status.KILLED


def test_an_assertion_with_a_message_is_killed():
    status, _ = classify(one(failure("AssertionError: shares must add up")), (NODE,), "assertion")
    assert status is Status.KILLED


def test_one_node_passing_is_survived():
    xml = suite(
        case("tests.test_x", "test_a", failure("assert 1 == 2")),
        case("tests.test_x", "test_b"),
    )
    status, reason = classify(xml, ("tests/test_x.py::test_a", "tests/test_x.py::test_b"), "assertion")
    assert status is Status.SURVIVED
    assert "test_b" in reason


def test_an_error_element_is_inconclusive():
    error = '<error message="failed on setup with &quot;ImportError: nope&quot;">body</error>'
    status, reason = classify(one(error), (NODE,), "assertion")
    assert status is Status.INCONCLUSIVE
    assert "test_a" in reason


def test_a_missing_node_is_inconclusive():
    xml = suite(case("tests.test_x", "test_a", failure("assert 1 == 2")))
    status, reason = classify(xml, (NODE, "tests/test_x.py::test_gone"), "assertion")
    assert status is Status.INCONCLUSIVE
    assert "test_gone" in reason


def test_a_skipped_node_is_inconclusive():
    skipped = '<skipped type="pytest.skip" message="no">where</skipped>'
    status, _ = classify(one(skipped), (NODE,), "assertion")
    assert status is Status.INCONCLUSIVE


def test_a_failure_of_another_type_is_inconclusive():
    status, _ = classify(one(failure("KeyError: 'k'")), (NODE,), "assertion")
    assert status is Status.INCONCLUSIVE


def test_pytest_fail_text_is_inconclusive():
    status, _ = classify(one(failure("Failed: some pytest.fail text")), (NODE,), "assertion")
    assert status is Status.INCONCLUSIVE


def test_did_not_raise_needs_failed_with_that_message():
    xml = one(failure("Failed: DID NOT RAISE &lt;class 'ValueError'&gt;"))
    assert classify(xml, (NODE,), "did-not-raise")[0] is Status.KILLED
    assert classify(xml, (NODE,), "assertion")[0] is Status.INCONCLUSIVE


def test_an_assertion_is_not_a_did_not_raise():
    status, _ = classify(one(failure("assert 1 == 2")), (NODE,), "did-not-raise")
    assert status is Status.INCONCLUSIVE


def test_malformed_xml_is_inconclusive_and_never_raises():
    status, reason = classify("<testsuites><testcase", (NODE,), "assertion")
    assert status is Status.INCONCLUSIVE
    assert "parse" in reason.lower()


def test_testcases_without_a_testsuites_wrapper_are_read():
    xml = f"<testsuite>{case(*CASE, failure('assert 1 == 2'))}</testsuite>"
    assert classify(xml, (NODE,), "assertion")[0] is Status.KILLED


def test_parametrized_class_node_maps_to_its_junit_key():
    node = "tests/test_x.py::TestC::test_y[a-1]"
    assert junit_key(node) == ("tests.test_x.TestC", "test_y[a-1]")
    xml = suite(case("tests.test_x.TestC", "test_y[a-1]", failure("assert 1 == 2")))
    assert classify(xml, (node,), "assertion")[0] is Status.KILLED


def test_module_level_and_backslash_nodes_map_to_their_junit_key():
    assert junit_key("tests/sub/test_z.py::test_q") == ("tests.sub.test_z", "test_q")
    assert junit_key("tests\\sub\\test_z.py::test_q") == ("tests.sub.test_z", "test_q")


def test_baseline_green_needs_every_node_present_and_passed():
    xml = suite(case("tests.test_x", "test_a"), case("tests.test_x", "test_b", failure("assert 1 == 2")))
    assert baseline_green(xml, ("tests/test_x.py::test_a",))[0] is True
    ok, reason = baseline_green(xml, ("tests/test_x.py::test_a", "tests/test_x.py::test_b"))
    assert ok is False
    assert "test_b" in reason
    ok, reason = baseline_green(xml, ("tests/test_x.py::test_gone",))
    assert ok is False
    assert "test_gone" in reason
    assert baseline_green("<broken", (NODE,))[0] is False


def test_a_failure_plus_teardown_error_in_one_testcase_is_inconclusive():
    both = failure("assert 1 == 2") + '<error message="failed on teardown with &quot;RuntimeError: x&quot;">b</error>'
    assert classify(one(both), (NODE,), "assertion")[0] is Status.INCONCLUSIVE
    assert baseline_green(one(both), (NODE,))[0] is False


@pytest.mark.parametrize("error_first", [True, False])
def test_a_duplicate_testcase_in_either_order_is_inconclusive(error_first):
    bad = case(*CASE, '<error message="failed on setup">b</error>')
    killed = case(*CASE, failure("assert 1 == 2"))
    xml = suite(bad, killed) if error_first else suite(killed, bad)
    status, reason = classify(xml, (NODE,), "assertion")
    assert status is Status.INCONCLUSIVE
    assert "test_a" in reason


def test_a_node_id_without_a_separator_is_inconclusive_and_never_raises():
    status, reason = classify(one(failure("assert 1 == 2")), ("tests/test_x.py",), "assertion")
    assert status is Status.INCONCLUSIVE
    assert "tests/test_x.py" in reason
    assert baseline_green(one(""), ("tests/test_x.py",))[0] is False


def test_an_unknown_expect_is_inconclusive_and_never_raises():
    status, reason = classify(one(failure("assert 1 == 2")), (NODE,), "bogus")
    assert status is Status.INCONCLUSIVE
    assert "bogus" in reason


def test_assert_prefix_needs_its_trailing_space():
    assert classify(one(failure("assertion failed oddly")), (NODE,), "assertion")[0] is Status.INCONCLUSIVE


def test_an_empty_node_list_is_never_killed():
    status, reason = classify(one(failure("assert 1 == 2")), (), "assertion")
    assert status is Status.INCONCLUSIVE
    assert "no nodes" in reason


def test_an_empty_node_list_is_never_baseline_green():
    ok, reason = baseline_green(one(""), ())
    assert ok is False
    assert "no nodes" in reason
