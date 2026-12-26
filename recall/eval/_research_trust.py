"""The trust policy research harnesses run under, and why it is not the production one.

A benchmark measures *retrieval quality*. It runs against LoCoMo, LongMemEval, BEIR and synthetic
corpora that have no tenant, no generation, and no published calibration artifact bound to them,
and that is not a defect in the harness: the whole point of a sweep is to score a corpus nobody
has certified yet. Under the production policy every one of those calls would refuse, and the
research path would be unable to measure the thing it exists to measure.

So the harnesses opt into `TrustPolicy.development()` **explicitly, here, once**. Three properties
matter and none of them are accidents:

1. It is a *separate callable*, not a default argument somewhere in `recall.trust`. A reader of
   `harness.py` sees `research_search` and can ask why; a silent default would have looked like
   ordinary search and quietly reopened the fail-open hole this session closed.
2. It lives outside `recall_mcp` and outside the adapters, so no serving path can reach it.
3. It still degrades honestly, but the honest-degradation SHAPE depends on whether the caller
   passed a `Calibration`. `recall/trust.py:trusted_search` gates the forced-`unverified` rewrite
   on `if calibration is None:`: with no calibration, every hit's verdict is overwritten to
   `unverified`, because the verdicts `evaluate()` just computed came from the uncalibrated 0.50
   floor and `ok` there would mean "cleared a threshold nobody chose". With an EXPLICIT
   calibration, that overwrite is skipped and `evaluate()`'s real verdicts (`ok`, `superseded`,
   `low_confidence`, ...) are left alone — `trust_state` still stays `degraded` and `calibrated`
   still stays False, so no caller reads this as a certified result, but the verdicts themselves
   are meaningful. Both `run_trust_eval` and `run_nearmiss_eval` always pass an explicit
   `calibration`, so neither reaches the forced-`unverified` branch this property used to
   describe unconditionally.

If you are writing a *serving* path and you find yourself importing this, that is the bug.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from recall.rerank import Reranker
from recall.security_policy import AccessContext, SourceSecurityPolicy, caller_may_egress, on_host_part
from recall.trust import trusted_search
from recall.trust_policy import TrustPolicy
from recall.types import TrustedResult

#: One shared instance; `TrustPolicy` is frozen, so sharing it is safe.
RESEARCH_POLICY = TrustPolicy.development()


def refuse_withheld_reranker(
    reranker: Reranker | None,
    env: Mapping[str, str] | None = None,
    policy: SourceSecurityPolicy | None = None,
    context: AccessContext | None = None,
) -> None:
    """Raise when `trusted_search` would replace or drop `reranker`, so no result names one that did not run."""
    on_host = on_host_part(reranker)
    if on_host is not reranker and not caller_may_egress(os.environ if env is None else env, policy, context):
        raise ValueError(
            "this search may not send text off the host, so it would not run the hosted re-ranker "
            "it was given. Evaluate without a source policy (RECALL_SOURCE_POLICY_FILE), or with a "
            "re-ranker that runs on this host."
        )


def research_search(*args: Any, **kwargs: Any) -> TrustedResult:
    """`trusted_search` in development mode, for benchmark and evaluation harnesses only.

    A caller that passes its own `policy` keeps it, so a harness that deliberately wants to
    measure strict-mode refusal behaviour can still do so. A withheld `reranker` is refused.
    """
    policy, context = kwargs.get("security_policy"), kwargs.get("access_context")
    refuse_withheld_reranker(kwargs.get("reranker"), kwargs.get("env"), policy, context)
    kwargs.setdefault("policy", RESEARCH_POLICY)
    return trusted_search(*args, **kwargs)
