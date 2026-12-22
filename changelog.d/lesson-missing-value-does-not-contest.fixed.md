* A later observation that names a rule's `rule_key` but states no `value` no longer contests the
  rule, and a rule that states no `value` is no longer contested by one that does. Before, the
  missing value was read as a disagreement, so a passing observation could withdraw an established
  rule. An explicit `value: null` is a stated value, and a failure that followed the rule still
  contests it with or without a value.
