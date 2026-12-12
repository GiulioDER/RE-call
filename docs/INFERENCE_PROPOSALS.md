# RE-call Inference Proposal Protocol

Version: 0.1.0

Status: Session 3 protocol and deterministic implementation. Proposal output is not trusted corpus
metadata.

## Purpose

The inference proposal layer identifies possible relationships across projected evidence while
preserving the retrieval and trust contracts. It returns typed Python values that can be consumed by
future MCP and CLI integrations. It does not edit frontmatter, promote trust verdicts, change
retrieval ranking, or mutate a reasoning graph.

## Typed Ports

The public protocol lives in `recall.reasoning_proposals`.

Provider neutral ports:

* `ClaimExtractor`: extracts evidence bound claims.
* `EntityResolver`: proposes canonical entity groupings and ambiguity.
* `RelationProposer`: proposes relationships across claims and entities.
* `ContradictionDetector`: detects incompatible claims.
* `ModelBackedProposalProvider`: optional model backed relation provider.

The deterministic implementation is `deterministic_inference_proposals()`. The orchestration entry
point is `proposal_report()`, which returns deterministic proposals plus optional model backed
proposals and in band provider failures.

## Proposal Schema

`InferenceProposal` contains:

* `source_evidence_ids`: concrete projected node ids.
* `proposed_relation`: `supersedes`, `contradicts`, `same_entity`, `references`,
  `declares_validity`, or `declares_status`. The last two are a document asserting something
  about itself rather than a relation between two documents; `object_id` carries the asserted
  value, for example `valid_from:2026-02-01` or `status:deprecated`. They exist as their own
  relations because recording them as `references` would put a false relation into an audit
  record. Only `supersedes` proposals can become graph candidate edges.
* `subject_id` and `object_id`.
* `explanation`.
* `provider_id`, `model_id`, `provider_revision`, and `pipeline_id`.
* `confidence`.
* `uncertainty`.
* `generation_id`.
* `status`: `candidate`, `rejected`, or `requires_review`.
* `rule_id`.
* immutable metadata.

Proposal identity is deterministic over schema version, generation identity, provider identity,
pipeline identity, relation endpoints, evidence ids, rule id, and status. `PROPOSAL_SCHEMA_VERSION`
is `2`; the bump from `1` changed every proposal id, which is intended, because an id minted under
a relation vocabulary that could not express validity must not be mistaken for one that can.

## Extracted Claims

`recall.truth_extraction` turns memo prose into structured claims on the ingest path, and
`ExtractedClaimProposalProvider` replays validated claims into this protocol as a
`ModelBackedProposalProvider`. It calls nothing itself: the engine ran at ingest.

Every extracted proposal is `requires_review` with `confidence` of `None`. The measured prior is
that the rule based attempt at this problem produced four candidates on a real 792 memo corpus and
all four were wrong on review, so an extracted proposal is a question for a human, not an answer.
`metadata["quote"]` carries the verbatim body span the claim was read from, which is what makes the
review possible at all.

Direction: for a supersession claim read from file F naming target T, `subject_id` is T (the
superseded document) and `object_id` is F. Reversing it would declare the live memo stale and
demote it beneath the one it replaced.

## Deterministic Rules

Session 3 implements high precision non model rules first:

* Explicit version naming, for example `policy_v1.md` to `policy_v2.md`. A version is `v` or `V`
  and digits after a separator or as the whole name, so `ipv4.md` and `ipv6.md` are two names. A
  series is one folder's files sharing a name without the version, so `a/plan_v1.md` and
  `b/plan_v2.md` are two series, as are `a/V1.md` and `b/V2.md`. When the version and date
  rules emit exact opposite proposal pairs, the version proposal is `requires_review` and
  both proposals say that the two disagree. This detects only exact opposite emitted pairs:
  with v1 dated March, v2 January and v3 February, the version proposal from v1 to v2 remains
  `candidate`, since the date rule instead emits v2 to v3 and v3 to v1.
* Direct textual references such as replaces, supersedes, supercedes, deprecates, updates, or
  revises. The file that holds the sentence is the superseder, unless a document is named right
  before the cue ("new.md replaces old.md" in meeting notes): then the named document is, and the
  proposal is `requires_review`. A negated or conditional cue proposes nothing.
* Repeated decision subjects with later validity starts. The subject is what a `decision:`,
  `decided:`, `choice:` or `policy:` line names (a status or a verdict names a state, not a
  subject), else the file name without its version. A subject is shared only inside one folder,
  so two teams' `decision: retention` are two decisions. At least one of the two memos must have
  a decision line (two memos that share only a file name are temporal ordering's), and both must
  be dated: each memo is paired with every memo of the next later start, so two memos with the
  same start both get a later third as successor, and are never ordered against each other.
* Contradictory validity windows with overlapping windows and opposing status language, grouped
  by the same subject in the same folder as the repeated-subject rule.
* Temporal ordering over the same normalized entity, the file name without its version, in its
  folder, paired by date as the repeated-subject rule pairs. An edge the repeated-subject rule
  already proposes is not proposed again under this rule.

A folder is the scope of a name for the version, subject and entity keys, so a layout that slices
one document's history into folders by time (`2026-01/decisions.md`, `2026-02/decisions.md`) is
not paired by these rules; an authored `supersedes:` or a direct textual reference still is.

`DETERMINISTIC_PROVIDER_REVISION` names the revision of these rules. A promoted edge records it,
and an accepted proposal writes it into the memo's derived block, so it is bumped when a rule
changes which pairs it proposes, in which direction or at which status, and not for a refactor or
a reworded explanation. Proposal ids hash it, so a bump changes every id. It is `session3-v3`
since version-only filenames retain their folder even when their versionless base is empty.

Explicit authored supersession edges remain more authoritative than inferred candidates. If an
authored edge already exists, deterministic rules do not duplicate it.

## Provider Failure Matrix

Optional providers are validated before their output is accepted. A provider cannot silently add or
drop proposals. Provider batches are atomic: if any item in a batch is malformed, no proposal from
that batch is accepted. Duplicate proposal ids are malformed rather than silently collapsed.
Failures are returned as:

* `timeout`.
* `malformed_output`.
* `wrong_cardinality`.
* `provider_error`.

Malformed output includes missing required fields, unknown relations, invalid or non-finite
confidence values, wrong generation identity, wrong pipeline identity, wrong provider identity,
absent evidence ids, duplicate proposal ids, non-canonical typed proposal ids, or citations to
unknown evidence.

## Safety Invariants

Corpus text remains data. Direct reference rules may record the matched corpus span in proposal
metadata, but explanations are library authored and do not copy adversarial instruction text.

Every accepted proposal cites at least one projected evidence id. Provider proposals citing unknown
evidence are rejected as malformed provider output.

`proposal_report()` requires either an explicit `pipeline_id` or a graph `pipeline_fingerprint`.
It does not substitute a shared sentinel pipeline identity.

Rejected model proposals are recorded in `rejected_proposals`. They are not silently dropped.

Conflicting proposals can coexist as `requires_review`. Confidence alone is not sufficient for
promotion to trusted evidence.

`proposal_to_graph_edge()` can represent a supersession proposal as an
`inferred_candidate_supersedes` graph edge. That edge remains separate from authored graph edges and
is not consumed by trust evaluation.

Deterministic text rules require graphs built with `include_text=True`. The text is projected under
a reserved metadata key and remains opt in so ordinary graph callers do not duplicate chunk bodies.

## Session 3 Control Artifact

The reproducible artifact generator is:

```powershell
.\.venv\Scripts\python.exe -m recall.eval.reasoning_session3
```

The checked in artifact is `results/reasoning_session3_proposals.json`. It contains the proposal
protocol reference, precision and recall on authored synthetic missing relationships, rejected
proposal examples, provider failure matrix, and side effect audit flags.

### How proposals are scored

`proposal_precision_recall` scores one `proposed_relation` at a time, so the four claim kinds are
never averaged into a single number. Two rules keep the score honest.

**Referrals are not assertions.** Only `candidate` proposals are scored. A `requires_review`
proposal is reported separately as `referred_proposals`, alongside `asserted_proposals` and a
`referral_rate`, and is never folded into precision. Counting referrals as predictions would let a
provider buy precision by relabelling every shaky proposal `requires_review`. The policy is the
`counted_statuses` and `referred_statuses` parameters rather than a hard coded constant; the two
must stay disjoint, and an unknown status raises rather than silently scoring zero.

Mind the two denominators. Precision divides by the deduplicated `(subject, object)` pair set,
while `asserted_proposals` and `referred_proposals` count raw proposals, because several rules can
fire on the same pair. Session 3 publishes three asserted proposals over two pairs, so
`true_positive / asserted_proposals` is 0.667 and is **not** the published precision of 1.0. The
key names carry the unit for exactly this reason.

**A rate with no data is not a score.** Precision is `NaN` when nothing was asserted and recall is
`NaN` when nothing was expected, matching `recall.eval.metrics.fraction_true`. This matters for the
rule based baseline, which proposes zero edges: precision `0.0` would read as "the rules were
wrong" when the truth is "the rules declined to answer", and recall `1.0` against an empty
expectation set is a perfect score derived from nothing.
