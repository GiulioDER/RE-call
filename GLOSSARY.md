# RE-call

RE-call is agent memory that returns a result only together with whether it can be trusted: each
**Hit** carries a **Verdict**, and a search with nothing trustworthy to return says so instead of
returning nearby text.

This file names the project's concepts and the one word to use for each. Decisions and the reasons
behind them are in [docs/adr/](docs/adr/).

## Memory

**Tenant**:
An isolated memory: every read and write happens inside exactly one, and nothing crosses between
them.
_Avoid_: namespace, workspace, account

**Corpus**:
Everything a **Tenant** holds: its **Sources** and their **Chunks**.
_Avoid_: knowledge base, dataset

**Source**:
One document in a **Corpus**, identified by its path or URI.
_Avoid_: doc, record

**Memo**:
A Markdown **Source** written as agent memory, which may declare a **Validity window** and a
**Supersession** in its frontmatter.
_Avoid_: note, memory file

**Chunk**:
A passage of a **Source**, and the unit RE-call retrieves, judges and cites.
_Avoid_: passage, snippet, segment

**Hit**:
A **Chunk** returned by a search, with its **Verdict**, confidence, **Provenance** and
**Validity window**.
_Avoid_: result (a result is the whole answer to one search), match

**Provenance**:
Where a **Chunk** came from (its **Source**, position and file) and when it first and last entered
the index.
_Avoid_: origin, metadata

**Validity window**:
The period in which a **Memo**'s claims hold, declared as `valid_from` and `valid_until`.
_Avoid_: TTL, expiry

**Supersession**:
A **Memo** declaring, with `supersedes`, that it replaces another **Source**, so the replaced
**Chunks** lose to it even when they score higher.
_Avoid_: override, newer version

**Successor**:
The **Source** that superseded a **Chunk**; when replacements chain, the newest one valid at the
time asked about.

**Authority**:
How a memory came to be believed: `policy`, `user_confirmed_decision`, `tool_observation`,
`model_inference`, or `unknown`.
_Avoid_: source type, trust level

**Observation**:
A **Memo** whose claim records one episode: what it was about, its outcome, the **Rules** it
followed. It never claims to hold for another episode.
_Avoid_: note, case study

**Rule**:
A **Memo** whose claim says it holds across episodes inside a scope, citing the **Observations** it
was drawn from. Its **Rule status**, not its writer, decides whether a task is shown it as a rule.
_Avoid_: lesson, insight

**Rule status**:
`established` (enough distinct episodes support the **Rule** and nothing later contradicts it),
`candidate`, `contested` or `retired`, computed when lessons are read.
_Avoid_: confidence, rule trust

## Index

**Pipeline fingerprint**:
The identity of everything that changes what retrieval returns: the embedder, the chunker and the
text search configuration. Two indexes are compatible only when their fingerprints match; equal
vector sizes prove nothing.
_Avoid_: model name, index version

**Generation**:
An immutable index of a **Corpus**, built under one **Pipeline fingerprint**. A new
**Generation** replaces an old one instead of changing it, and searches are served from the
active one.
_Avoid_: index, snapshot, version

**Manifest**:
The exact list of **Source** objects, each pinned by version and digest, that a **Generation** is
built from.
_Avoid_: source list, inventory

**Lineage**:
The fingerprints that say how a **Generation** was built. A **Calibration** or a running embedder
whose lineage does not match cannot vouch for that **Generation**'s **Hits**.
_Avoid_: provenance (that is per **Chunk**)

**Lite**:
RE-call in one local SQLite file for one project, with no **Generations**; its **Calibration** is
bound to the file.
_Avoid_: local mode, SQLite mode

## Trust

**Calibration**:
A threshold measured for one **Generation** against a query set, which turns a similarity score
into a confidence and decides which **Hits** are confident enough.
_Avoid_: threshold (the calibration holds it), tuning

**Certified**:
The status of a published **Calibration** whose **Lineage** and query set still match the
**Generation** it serves. Every other status (`missing`, `stale`, `uncertified`, `draft`,
`rejected`, `superseded`) cannot back a **Verdict** in **Strict mode**.
_Avoid_: validated, approved

**Carry-forward**:
Re-verifying a **Certified** **Calibration**'s threshold, held fixed, on a changed corpus with the
query set it was fitted on. The threshold is carried, never the certification; how far a corpus
may drift before a refit is due is each store's own rule.
_Avoid_: inheritance, reuse, provenance (that is per **Chunk**)

**Trust gate**:
The check every search passes through, including reasoning and fact paths: it gives each **Hit**
a **Verdict** and decides whether the search **Abstains**.
_Avoid_: filter, guard, safety layer

**Verdict**:
The **Trust gate**'s judgement on one **Hit**. `ok` is the only verdict an answer may rest on;
every other one (for example `superseded`, `expired`, `low_confidence`, `unverified`) names why
not.
_Avoid_: score, label, status

**Abstain**:
To answer a search with no **Hit** to rely on and a reason, because none earned `ok`. An
abstention is an answer from a working **Trust gate**.
_Avoid_: empty result, failure, refusal

**Corpus gap**:
An abstention because the **Corpus** holds nothing relevant, as opposed to relevant text that did
not earn `ok` (`no_supporting_evidence`).

**Refusal**:
A search stopped before retrieval because the **Trust gate** cannot vouch for anything, carrying a
**Failure code** and no corpus text.
_Avoid_: abstention, error

**Failure code**:
The stable, machine readable reason for a **Refusal** or a **Degraded** result, such as
`CALIBRATION_STALE` or `LINEAGE_MISMATCH`. Callers automate on them, so their spelling is part of
the API.
_Avoid_: error code, reason string

**Strict mode**:
The default trust mode: without a **Certified** **Calibration** bound to the active
**Generation**, a search is a **Refusal**.
_Avoid_: production mode, safe mode

**Development mode**:
The trust mode that still retrieves without a **Certified** **Calibration**, and marks the result
**Degraded** in band.
_Avoid_: relaxed mode, debug mode

**Trusted**:
The trust state of a result whose **Verdicts** a **Certified** **Calibration**, bound to its
**Generation**, backed.

**Degraded**:
The trust state of a result returned in **Development mode** without that backing; it is never
reported as trustworthy.
_Avoid_: partial, best effort

**Atomic rescue**:
An optional step of the **Trust gate** that matches a query against short views of each
**Chunk**'s text, so a fact stated in one sentence of a long **Chunk** can still earn `ok`; it
moves at most one **Hit** into the result.
_Avoid_: micro search, rescue pass

**Rescue artifact**:
The views an **Atomic rescue** matches against, built for one **Generation** and one
**Calibration**; the **Trust gate** serves it only while its **Lineage** matches both.
_Avoid_: rescue index, micro artifact

**Answerability judge**:
An optional hosted model that says whether the returned evidence states the answer. In `annotate`
mode, the default, it only reports; in `admit` mode it can turn a `low_confidence` **Hit** into
`ok`.
_Avoid_: verifier, LLM check

## Facts

**Atomic fact**:
A single structured claim that may be applied to memory only after the **Provenance controller**
authorizes it.
_Avoid_: claim, assertion, triple

**Evidence card**:
An immutable record of trusted evidence, created by RE-call and referred to by its identifier,
that an **Atomic fact** must cite.
_Avoid_: citation, quote

**Provenance controller**:
The deterministic check that authorizes an **Atomic fact** against its **Evidence cards** before
it is recorded. A model cannot authorize a fact with prose.
_Avoid_: validator, fact checker

**Fact ledger**:
The append only record of authorized **Atomic facts**, from which the current facts are projected.
_Avoid_: fact store, database
