"""Advisory support and calibration coverage carried with a retrieval result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


#: The vocabularies of the support and coverage diagnostics, read by the dataclasses below, the
#: report validator and the reasoning response decoder, so a new state cannot reach one of them only.
#: `stated` and `not_stated` are a judge's verdict; `failed` (the call raised, the deadline passed
#: or the judge's own limits refused it) and `unparsed` (no reply passed the strict parser) mean
#: the judge gave none, never that support holds.
SupportStatus = Literal["not_checked", "stated", "not_stated", "failed", "unparsed"]
SupportScope = Literal["returned_evidence"]
SupportMethod = Literal["llm_judge"]
CoverageStatus = Literal["measured", "unmeasured", "unavailable"]
CoverageMethod = Literal["synthetic_corpus_probes"]
UnknownTermGate = Literal["checked", "unavailable", "disabled", "not_run"]
SYNTHETIC_PROBES: CoverageMethod = "synthetic_corpus_probes"


ELIGIBILITY_NOTE = (
    " Citable passages passed retrieval trust checks; this does not establish that they "
    "answer the question. Whatever query_support says, establish that each cited passage "
    "supports the claim before answering: a judge's verdict is advisory and checks no claim. "
    "Retrieval confidence is not answer correctness."
)


@dataclass(frozen=True)
class QuerySupport:
    """Whether a judge checked that the returned evidence states the answer.

    `not_checked` unless the opt-in judge (`recall.answerability`) ran; a verdict here never
    changes retrieval verdicts. `method` and `model` are set exactly when a judge ran.
    """

    status: SupportStatus = "not_checked"
    scope: SupportScope = "returned_evidence"
    method: SupportMethod | None = None
    model: str | None = None

    def __post_init__(self) -> None:
        judged = self.status != "not_checked"
        if judged != (self.method is not None) or judged != (self.model is not None):
            raise ValueError("query_support method and model are set exactly when a judge ran")


@dataclass(frozen=True)
class CalibrationCoverage:
    """Optional synthetic diagnostics, never a certification of this query's answerability.

    Missing or differently bound measurements are unmeasured. An optional reader failure is
    unavailable, distinct from absence. A carried calibration does not inherit its parent's
    near-miss measurements. The report's per-class states remain authoritative.
    """

    calibration_id: str | None = None
    status: CoverageStatus = "unmeasured"
    method: CoverageMethod | None = None
    # Compared, never hashed: a dict is unhashable, and a frozen result carrying a measured report
    # must hash like one carrying none (the identity fields above still decide the hash).
    report: dict[str, Any] | None = field(default=None, hash=False)


#: Advisory answerability signal for the citable passages.
#: `unconfirmed`: in-vocabulary near-miss coverage is provisional or unavailable and no judge
#: said `stated`. An `ok` hit may be about a neighbouring topic.
#: `judge_stated`: the answerability judge said the cited evidence states the answer.
#: `calibration_covered`: the fit rejected at least `PROVISIONAL_BAR` of its in-vocabulary probes.
#: `not_applicable`: nothing is citable, so there is no answer to check.
AnswerCheck = Literal["unconfirmed", "judge_stated", "calibration_covered", "not_applicable"]

UNCONFIRMED_ADVICE = (
    " UNCONFIRMED: the cited passages have no positive judge verdict or qualifying near-miss "
    "coverage. An ok hit may be about a neighbouring topic. Read the cited passages and say you "
    "don't know if none states the answer."
)


def answer_check(
    has_answer: bool, query_support: QuerySupport, coverage: CalibrationCoverage,
) -> AnswerCheck:
    """Report the advisory answerability signal for a result's citable passages.

    `has_answer` is whether anything is citable for the present state. A judge's `stated` wins
    over the calibration, because it judged this query's own evidence; any other judge status
    leaves the calibration to decide, since `failed` and `unparsed` gave no verdict and
    `not_stated` in annotate mode left the hits standing.
    """
    if not has_answer:
        return "not_applicable"
    if query_support.status == "stated":
        return "judge_stated"
    report = coverage.report
    if report is not None and report.get("provisional_in_vocabulary") is False:
        return "calibration_covered"
    return "unconfirmed"


def merge_calibration_coverage(
    initial: CalibrationCoverage, *expanded: CalibrationCoverage,
) -> CalibrationCoverage:
    """Carry identical diagnostics; mixed fits or measurements have no aggregate report."""
    if all(coverage == initial for coverage in expanded):
        return initial
    calibration_id = initial.calibration_id if all(
        coverage.calibration_id == initial.calibration_id for coverage in expanded
    ) else None
    return CalibrationCoverage(calibration_id=calibration_id)
