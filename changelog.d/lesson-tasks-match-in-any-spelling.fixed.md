* `recall.lessons.task_lessons` matches a task's `scope` and `instance` with a rule's `scope` and an
  observation's `instance` in any Unicode spelling. Before, a task that spelled a name or value
  another way than the memo was shown no rule and no case.
* A new claim whose `scope` or `instance` gives one name two values under two Unicode spellings is
  refused, as one with two values under the same spelling already was. An exact retry of a request
  already published still returns its receipt, and a stored claim is read as before.
