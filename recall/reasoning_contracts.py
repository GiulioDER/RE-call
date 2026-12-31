"""Shared request, provider, and graph result types for reasoning."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime
from typing import Literal, Protocol

from recall.evidence import ANSWER_PROFILES, AnswerEnvelope, AnswerProfile, EvidencePolicy
from recall.observability import PerformanceTrace
from recall.provider_metadata import ProviderMetadata
from recall.reasoning_expansion import ReasoningExpansionProvider, ReasoningExpansionRetriever
from recall.reasoning_graph import ReasoningGraphProjection
from recall.reasoning_planner import ReasoningBudget
from recall.reasoning_proposals import InferenceProposal, ProposalProtocolReport
from recall.reasoning_response import GraphExpansionMode
from recall.types import ScoredChunk, TrustedResult


ReasoningPolicyName = Literal[
    "retrieval_only",
    "evidence_assembly",
    "proposal_assisted",
    "review_required",
]


class ReasoningRetriever(Protocol):
    def __call__(self, request: "ReasoningRequest") -> TrustedResult: ...


class ReasoningGraphProvider(Protocol):
    def __call__(
        self, request: "ReasoningRequest", retrieval: TrustedResult
    ) -> ReasoningGraphProjection: ...


class ReasoningProposalProvider(Protocol):
    def __call__(
        self,
        request: "ReasoningRequest",
        graph: ReasoningGraphProjection,
        retrieval: TrustedResult,
    ) -> Sequence[InferenceProposal] | ProposalProtocolReport: ...


class ReasoningGraphExpansionProvider(Protocol):
    def __call__(
        self, request: "ReasoningRequest", retrieval: TrustedResult
    ) -> "SemanticGraphExpansionResult": ...


ReasoningAnswerProvider = Callable[[str, str], str | dict[str, object] | AnswerEnvelope]


class ProviderMetadataSource(Protocol):
    """Optional provider hook for best effort reasoning execution metadata."""

    def provider_metadata(self) -> ProviderMetadata: ...


@dataclass(frozen=True)
class GenerationSelection:
    """Generation identity the reasoning run is allowed to use."""

    generation_id: str | None = None
    pipeline_fingerprint: str | None = None
    corpus_fingerprint: str | None = None


@dataclass(frozen=True)
class ReasoningPolicy:
    """Explicit policy for how far the public reasoning API may go.

    `name` overrides two flags whatever the caller passed: `proposal_assisted` turns
    `allow_proposal_guided_expansion` on, and `review_required` turns it and
    `require_human_review_on_proposals` on. `require_certified_evidence` abstains with
    `uncertified_evidence` unless the bundle is trusted. `allow_retrieval_expansion` runs the
    bounded depth and model expansion. `graph_expansion` is `off` or `one_hop`.
    """

    name: ReasoningPolicyName = "evidence_assembly"
    require_certified_evidence: bool = True
    allow_proposal_guided_expansion: bool = False
    allow_retrieval_expansion: bool = False
    require_human_review_on_proposals: bool = False
    graph_expansion: GraphExpansionMode = "off"

    def __post_init__(self) -> None:
        if self.name == "proposal_assisted" and not self.allow_proposal_guided_expansion:
            object.__setattr__(self, "allow_proposal_guided_expansion", True)
        if self.name == "review_required":
            object.__setattr__(self, "allow_proposal_guided_expansion", True)
            object.__setattr__(self, "require_human_review_on_proposals", True)
        if self.graph_expansion not in {"off", "one_hop"}:
            raise ValueError("graph_expansion must be 'off' or 'one_hop'")


@dataclass(frozen=True)
class ReasoningProviderPorts:
    """Provider ports consumed by :func:`reason`."""

    retriever: ReasoningRetriever
    graph_provider: ReasoningGraphProvider | None = None
    proposal_provider: ReasoningProposalProvider | None = None
    expansion_provider: ReasoningExpansionProvider | None = None
    expansion_retriever: ReasoningExpansionRetriever | None = None
    graph_expansion_provider: ReasoningGraphExpansionProvider | None = None
    answer_provider: ReasoningAnswerProvider | None = None
    #: An answer provider is configured, but this caller's evidence may not leave the host.
    answer_withheld: bool = False
    expansion_withheld: bool = False


@dataclass
class _ReasoningRequestContext:
    """Mutable execution state shared by providers during one reasoning request."""

    query_vector: list[float] | None = None
    performance: PerformanceTrace | None = None
    #: Model calls spent by retrieval expansion; the planner counts them only when it runs.
    expansion_model_calls: int = 0


@dataclass
class ReasoningRequest:
    """Typed public request for one reasoning run."""

    query: str
    tenant_id: str
    generation: GenerationSelection
    providers: ReasoningProviderPorts
    policy: ReasoningPolicy = ReasoningPolicy()
    budget: ReasoningBudget = ReasoningBudget()
    evidence_policy: EvidencePolicy = EvidencePolicy()
    as_of: datetime | None = None
    known_as_of: datetime | None = None
    policy_scope: str | None = None
    #: The answer prompt `_answer_from_evidence` renders: ``dated`` (the default since 2026-09-29,
    #: `recall.evidence.DATED_READER_CONTRACT`), whose question date is ``as_of`` when the caller
    #: pinned one and the moment of the call otherwise, or the ``plain`` opt-out.
    answer_profile: AnswerProfile = "dated"
    _context: _ReasoningRequestContext = dataclass_field(
        default_factory=_ReasoningRequestContext,
        repr=False,
        compare=False,
    )

    @property
    def generation_id(self) -> str | None:
        return self.generation.generation_id

    def __post_init__(self) -> None:
        if self.answer_profile not in ANSWER_PROFILES:
            raise ValueError(f"answer_profile must be one of {ANSWER_PROFILES}")
        if self.policy.graph_expansion == "off" and self.budget.max_graph_hops != 0:
            raise ValueError("graph_expansion='off' requires max_graph_hops=0")
        if self.policy.graph_expansion == "one_hop" and self.budget.max_graph_hops != 1:
            raise ValueError("graph_expansion='one_hop' requires max_graph_hops=1")


@dataclass(frozen=True)
class SemanticGraphExpansionResult:
    """The bounded result of one semantic graph expansion.

    ``scored_candidates`` is populated only by the graph first serving adapter. Those candidates
    are deliberately still untrusted: the adapter protects the direct prefix and assembles the
    final context before the single trust evaluation at the retrieval boundary.
    """

    retrieval: TrustedResult
    readiness: str
    entities_inspected: int = 0
    relations_inspected: int = 0
    candidates_discovered: int = 0
    candidates_rejected: int = 0
    relation_seed_activations: Mapping[str, int] = dataclass_field(default_factory=dict)
    relation_candidates_accepted: Mapping[str, int] = dataclass_field(default_factory=dict)
    relation_new_trusted_evidence: Mapping[str, int] = dataclass_field(default_factory=dict)
    diagnostics_encountered: int = 0
    latency_ms: float = 0.0
    #: Pairs of (rejection reason, event count) from relation and candidate admission.
    #: A relation can be rejected before any candidate is discovered, so these are not counts
    #: of unique candidates. The provider owns the reasons (for example "relation_non_authored"
    #: or "missing_query_score"); the pairs are surfaced
    #: verbatim as :attr:`ReasoningDiagnostics.graph_admission_rejections`.
    admission_rejections: tuple[tuple[str, int], ...] = ()
    #: Pairs of (reason, count) for a refusal of the WHOLE expansion, before any candidate is
    #: discovered. Counted rather than made a bare flag so the shape matches
    #: :attr:`admission_rejections` and a sweep can aggregate both the same way.
    expansion_refusals: tuple[tuple[str, int], ...] = ()
    gate_reason: str | None = None
    policy_fingerprint: str | None = None
    scored_candidates: tuple[ScoredChunk, ...] = ()
