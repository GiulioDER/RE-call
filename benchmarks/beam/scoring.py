"""Answer generation, rubric judging, and metrics for the BEAM benchmark.

Prior work: Mem0's BEAM harness, whose answerer, judge and rubric this module reuses unchanged
(moved here from ``benchmarks.beam.run``, which declares the same source).
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from typing import Any

from benchmarks.beam.dataset import Question
from benchmarks.beam.prompts import (
    BEAM_JUDGE_SYSTEM_PROMPT,
    get_beam_answer_generation_prompt,
    get_beam_nugget_judge_prompt,
)
from benchmarks.llm import Completer, is_terminal

#: The exact string the vendored answerer prompt instructs the model to emit when the retrieved
#: memories do not support an answer (rule 4). Detecting it is how an abstention is counted; it is
#: matched loosely (case- and punctuation-insensitive, prefix) because models add trailing prose.
REFUSAL = "i don't have enough information to answer this question"


#: A nugget score is one of three values. Upstream clamps the judge's raw number to this ladder,
#: and the published cells are means over it — so the same clamp is applied here rather than a
#: continuous score that would be a different metric wearing the same name.
def _clamp(raw: float) -> float:
    if raw >= 0.75:
        return 1.0
    if raw >= 0.25:
        return 0.5
    return 0.0


def _looks_like_refusal(answer: str) -> bool:
    """True when the answer is the harness's own refusal string.

    Normalises apostrophes and whitespace before matching: a model that emits a typographic
    apostrophe is refusing just as much as one that emits an ASCII one, and counting the first as
    an answer would understate abstention for exactly the systems that abstain most.
    """
    normalised = re.sub(r"\s+", " ", answer.replace("’", "'")).strip().lower()
    return normalised.startswith(REFUSAL)


def _parse_judge(raw: str) -> tuple[float | None, str]:
    """Pull ``{"score", "reason"}`` out of the judge's reply.

    A judge reply that cannot be parsed is NOT silently scored 0.0 — that would convert a harness
    failure into evidence against whichever system happened to be judged. It returns None and the
    raw text, and the caller counts it as an error that appears in the artifact.

    None rather than NaN, and that is a change: `json.dumps` writes NaN as a bare `NaN` token,
    which is not valid JSON (jq, `JSON.parse` and Postgres jsonb all reject it), and this value
    goes straight into `nugget_scores` and out to both the sidecar and the artifact. Every reader
    of the score goes through `is_number`, which excludes None and NaN alike.
    """
    text = raw.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            raw_score = obj["score"]
            score = float(raw_score)
            if not isinstance(raw_score, bool) and math.isfinite(score):
                return _clamp(score), str(obj.get("reason", ""))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
    return None, text[:300]


def is_number(score: object) -> bool:
    """Is `score` a real, finite-enough number to average?

    Excludes both NaN (an unparseable judge reply) and None (a judge call that never returned).
    A plain `score == score` NaN test does NOT exclude None, since `None == None` is True, and
    `statistics.mean` raises on it — which is the trap that comes with using None to keep the
    artifact JSON-valid. `bool` is excluded because it is an `int` subclass and a `True` here would
    silently average as 1.0.
    """
    return isinstance(score, (int, float)) and not isinstance(score, bool) and score == score


def judge_answer(
    question: Question, answer: str, judge: Completer
) -> tuple[float, list[dict[str, Any]], int]:
    """Score one answer against every rubric nugget. Returns (mean score, per-nugget, errors).

    Upstream judges each nugget in its own call and averages, so this does too: batching the
    rubric into a single call is cheaper and measurably more lenient, which would silently move
    every cell relative to the published ones.
    """
    scores: list[dict[str, Any]] = []
    errors = 0
    for nugget in question.rubric:
        try:
            raw = judge(
                BEAM_JUDGE_SYSTEM_PROMPT,
                get_beam_nugget_judge_prompt(question.question, nugget, answer),
            )
        except Exception as exc:  # noqa: BLE001 - degraded to NaN below, or re-raised if terminal
            # The SAME degradation an unparseable reply already gets, reached by a different
            # route. `benchmarks/llm.py` now raises where it used to return "", and without this
            # the exception left the loop, escaped `score_question`, and cost `_run_pool` the
            # whole question — including the generated answer, the expensive half. One nugget
            # failing is worth one NaN, which `usable` filters and `judge_errors` counts.
            if _is_terminal(exc):
                # Not quarantinable: a dead account fails every remaining nugget of every
                # remaining question, and degrading it would fill the artifact with unscored rows
                # and still report a completed run.
                raise
            # None, not NaN, and for the reason the `--no-judge` path below already gives:
            # `json.dumps` emits a bare `NaN` token, which is not valid JSON, and `nugget_scores`
            # goes straight into the sidecar and the artifact. Keeping the paid work is worth
            # nothing if what gets kept cannot be parsed. One failed nugget out of two is enough.
            score, reason = None, f"judge call failed: {type(exc).__name__}: {exc}"[:300]
        else:
            score, reason = _parse_judge(raw)
        if not is_number(score):
            errors += 1
        scores.append({"nugget": nugget, "score": score, "reason": reason})
    # ⚠️ `is_number`, not `s["score"] == s["score"]`. That NaN test admits None, because
    # `None == None` is True, and `statistics.mean` then raises on it — so the obvious swap of NaN
    # for None above would have turned a degraded nugget into a crash.
    usable = [s["score"] for s in scores if is_number(s["score"])]
    return (statistics.mean(usable) if usable else float("nan")), scores, errors


def score_question(
    question: Question,
    memories: list[dict[str, str]],
    answerer: Completer,
    judge: Completer | None,
    cutoff: int,
) -> dict[str, Any]:
    """Retrieve-free scoring of one question: generate an answer, then judge it.

    `judge=None` generates WITHOUT judging. BEAM's judge reads only
    ``(question, nugget, answer)`` — never the retrieved context — so a row produced here carries
    everything `judge_answer` will later need, and a generate-only run can be scored afterwards
    with no regeneration and no second retrieval. That is the whole point of the mode: the answers
    are the expensive half, and which scoring protocol runs over them (an LLM judge, a human
    labelling pass, or both) is a decision worth keeping open after the money is spent.

    `context` and `memories` are persisted even though no judge consumes them. They are what makes
    grounding and faithfulness analysis possible later, and what lets a DIFFERENT answerer be run
    over the same retrieval without paying for retrieval again. Storing the prompt actually sent,
    rather than reconstructing it later from a config, also means a change to
    `get_beam_answer_generation_prompt` cannot silently reinterpret an old artifact.
    """
    context = get_beam_answer_generation_prompt(question.question, memories, top_k=cutoff)
    answer = answerer("", context)
    if "ANSWER:" in answer:
        answer = answer.rsplit("ANSWER:", 1)[-1].strip()
    judged = judge is not None
    if judge is not None:
        mean, nuggets, errors = judge_answer(question, answer, judge)
    else:
        # None, not NaN. `json.dumps` emits a bare `NaN` token, which is not valid JSON: jq,
        # JSON.parse and Postgres jsonb all reject it, and with --no-judge that is EVERY row of a
        # deliverable whose whole purpose is to be scored later by something else. `judged: false`
        # and `judgment: "UNJUDGED"` already carry the state. Verified: allow_nan=False rejects it.
        mean, nuggets, errors = None, [], 0
    # `mean is not None and mean == mean` rather than an isinstance test: the question is "is
    # there a number", and a type check would silently reclassify an int mean (which
    # statistics.mean can return) from PASS to ERROR.
    mean_number = mean if (mean is not None and mean == mean) else None
    if not judged:
        # NOT "ERROR". An unjudged row and a row whose judge failed are different states, and
        # `aggregate` counts every non-numeric score as an error — so reusing ERROR here would
        # report a clean generate-only run as 300 judge failures.
        judgment = "UNJUDGED"
    else:
        judgment = (
            ("PASS" if (mean_number or 0.0) >= 0.5 else "FAIL")
            if mean_number is not None
            else "ERROR"
        )
    return {
        "question_id": question.question_id,
        "question_type": question.question_type,
        "difficulty": question.difficulty,
        "question": question.question,
        "rubric": question.rubric,
        "memories_retrieved": len(memories),
        "memories_evaluated": min(len(memories), cutoff),
        # The evidence itself, not just its cardinality. `memories_evaluated` counts what the
        # answerer saw; this is what it saw.
        "memories": list(memories[:cutoff]),
        "context": context,
        "generated_answer": answer,
        "abstained": _looks_like_refusal(answer),
        "retrieval_empty": not memories,
        "judged": judged,
        # `mean_number`, not `mean`. The raw value is NaN when every nugget failed, and
        # `json.dumps` writes that as a bare `NaN` token which is not valid JSON. `aggregate`
        # at the `scored = [...]` filter below already excludes non-numbers, so None is read
        # exactly as NaN was.
        "score": mean_number,
        "judgment": judgment,
        "nugget_scores": nuggets,
        "judge_errors": errors,
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """BEAM's published metrics, plus the two abstention rates our methodology requires.

    `avg_score` is the headline Mem0 publishes (their 64.1 at 1M is `avg_score` 0.6409, NOT the
    70.14 % pass rate); both are reported so neither can be mistaken for the other.

    A row from a generate-only run carries ``judged: False`` and a NaN score. Those are counted
    SEPARATELY from judge errors: both are non-numeric scores, but "never asked" and "asked and
    failed" are different facts, and folding them together would report an intentional
    generate-only run as a total judge outage. Rows written before this field existed have no
    ``judged`` key and default to True, so older artifacts aggregate exactly as they did.

    The judge-independent signals — abstention, false-abstention, empty retrieval — are ALSO
    reported over every row in `retrieval_all_rows`, because they are measurable without spending
    anything and a generate-only run would otherwise report `None` for facts it actually holds.
    They are a separate block rather than a widened denominator: the existing rates are computed
    over judged rows and published that way, and silently changing what they average over would
    move numbers that are already in an article.
    """
    judged_rows = [r for r in rows if r.get("judged", True)]
    unjudged_rows = [r for r in rows if not r.get("judged", True)]
    scored = [r for r in judged_rows if isinstance(r["score"], (int, float)) and r["score"] == r["score"]]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        by_type[row["question_type"]].append(row)

    abstention_rows = by_type.get("abstention", [])
    answerable = [r for r in scored if r["question_type"] != "abstention"]

    all_abstention = [r for r in rows if r["question_type"] == "abstention"]
    all_answerable = [r for r in rows if r["question_type"] != "abstention"]

    return {
        "overall": {
            "n": len(scored),
            "errors": len(judged_rows) - len(scored),
            "unjudged": len(unjudged_rows),
            "avg_score": round(statistics.mean(r["score"] for r in scored), 4) if scored else None,
            "accuracy_pct": round(
                100 * sum(1 for r in scored if r["score"] >= 0.5) / len(scored), 2
            )
            if scored
            else None,
        },
        "abstention": {
            "n": len(abstention_rows),
            # Did the system withhold when withholding was correct?
            "abstain_rate": round(
                sum(1 for r in abstention_rows if r["abstained"]) / len(abstention_rows), 4
            )
            if abstention_rows
            else None,
            "avg_score": round(statistics.mean(r["score"] for r in abstention_rows), 4)
            if abstention_rows
            else None,
        },
        "false_abstain": {
            # Did it withhold when an answer was available? Reported over the OTHER nine
            # categories, never folded into the abstention rate above.
            "n": len(answerable),
            "rate": round(sum(1 for r in answerable if r["abstained"]) / len(answerable), 4)
            if answerable
            else None,
            "retrieval_empty_rate": round(
                sum(1 for r in answerable if r["retrieval_empty"]) / len(answerable), 4
            )
            if answerable
            else None,
        },
        "by_question_type": {
            qt: {
                "n": len(items),
                "avg_score": round(statistics.mean(i["score"] for i in items), 4),
                "accuracy_pct": round(
                    100 * sum(1 for i in items if i["score"] >= 0.5) / len(items), 2
                ),
            }
            for qt, items in sorted(by_type.items())
        },
        # Judge-independent, over EVERY row including unjudged ones. `abstained` is derived from
        # the answer text and `retrieval_empty` from the retrieval itself, so neither needs a
        # judge; a generate-only run holds both facts and should not report None for them.
        "retrieval_all_rows": {
            "n": len(rows),
            "abstention": {
                "n": len(all_abstention),
                "abstain_rate": round(
                    sum(1 for r in all_abstention if r["abstained"]) / len(all_abstention), 4
                )
                if all_abstention
                else None,
            },
            "false_abstain": {
                "n": len(all_answerable),
                "rate": round(
                    sum(1 for r in all_answerable if r["abstained"]) / len(all_answerable), 4
                )
                if all_answerable
                else None,
                "retrieval_empty_rate": round(
                    sum(1 for r in all_answerable if r["retrieval_empty"]) / len(all_answerable), 4
                )
                if all_answerable
                else None,
            },
        },
    }


def _is_terminal(exc: Exception) -> bool:
    """A failure about the ACCOUNT, not about the question. Kept as a name because `_run_pool`
    reads it twice, but the policy now lives in `benchmarks.llm` because four drivers need it.

    This used to be a private tuple of substrings matched against the rendered exception, which
    had false positives on our OWN errors in both directions: `max_tokens=1402` contains "402" and
    so did any provider-chosen `finish_reason` carrying it, so one truncation at an unlucky
    ceiling, or one string the provider picked, aborted the whole run. `benchmarks.llm.is_terminal`
    excludes our own types, treats a numeric status as decisive, and keeps the markers only for
    transports that carry no status.
    """
    return is_terminal(exc)
