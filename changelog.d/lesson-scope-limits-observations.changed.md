* In `recall.lessons` an observation from outside a rule's `scope` no longer supports or contests the
  rule. It is outside when its `instance` gives, for a name the scope fixes, a value the scope does
  not allow; `*` allows every value, and an instance that does not state the name still counts.
  Names and values match in any Unicode spelling. An observation whose `instance` gives one name in
  two Unicode spellings with different values no longer supports any rule, even one with no `scope`;
  it can still contest a rule and still match as a case.
  Before, a failure in one repository contested a rule scoped to another, and a pass there helped
  to establish it. A rule's status and support count may change on upgrade: one contested only from
  outside its scope is no longer `contested`, and one that needed support from outside its scope
  drops from `established` to `candidate`.
