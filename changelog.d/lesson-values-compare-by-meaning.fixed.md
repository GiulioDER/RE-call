* `recall.lessons` compares the `value` of a rule and an observation by what it says. `true` and `1`,
  like `false` and `0`, no longer agree, and two Unicode spellings of one string no longer differ,
  also inside lists and mappings. A `rule_key` now matches in any Unicode spelling. Before, a later
  observation of `true` left a rule valued `1` uncontested, and a pass that spelled the same text
  another way contested the rule. `1` and `1.0` still agree. A rule's status and support count may
  change on upgrade.
