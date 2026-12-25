# Rules apart from observations

`recall.lessons` keeps a rule drawn from past episodes apart from the observations it was drawn
from, so a note about one task is never served to another task as a general rule.

## Reach it

Import it: a harness writes each episode with `AssistantMemos.remember(..., claim={"class":
"observation", ...})`, a proposed rule with `claim={"class": "rule", "evidence": [...], ...}`,
and before the next task calls `recall.lessons.task_lessons(store, result, scope=..., instance=...)`
on a trusted search result. There is no command or MCP tool.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_lessons.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Support counts distinct episodes, not memos: one episode written up twice supports a rule once.
- A superseded observation does not support a rule. The replacement supports it only if the rule's
  `evidence` names the replacement. An observation that is only expired or not yet valid still
  counts.
- An observation outside a rule's `scope` neither supports nor contests it: its `instance` gives, for
  a name the scope fixes, a value the scope does not allow. The value `*` allows every value. An
  instance that does not state a name the scope fixes is not outside, so it still counts. One stored
  with conflicting values for a name is not outside either: it still contests, and never supports.
- A superseded observation stops contesting a rule once its chain of corrections reaches a valid one
  that nothing supersedes at that time. A correction since forgotten or pruned counts; a withdrawn
  one does not. Failures that only supersede each other reach none, so the rule stays `contested`.
- `true` and `1` are different values, as are `false` and `0`, while `1` and `1.0` are the same. Two
  Unicode spellings of one string, or of one `rule_key`, are the same. So are two spellings of a
  name or value when an observation's `instance` is held against a rule's `scope`. A `value` mapping
  with two keys that are spellings of one name agrees only with a mapping that has the same keys as
  written; its values follow the same rule.
- A task's `scope` and `instance` match a rule's `scope` and an observation's `instance` in any
  Unicode spelling. A new claim whose `scope` or `instance` gives one name two values under two
  spellings is refused; a `value` mapping is not checked for this.
- A memo with a malformed claim is not an error at read time; it is in no block, the same as a
  memo with no claim.
- Revision through the fact ledger needs no code here: a rule written with a `fact` and
  `settle=True` supersedes the earlier rule for the same key, and a superseded rule reads `retired`.
- A path two indexed folders hold is two memos, each with its own claim and state, named by its
  absolute source. `evidence` and `follows` name a memo by its file stem alone: a cited stem two
  memos share supports nothing, and a later failure that followed a shared rule stem contests
  both copies.
