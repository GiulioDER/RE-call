* A memo can now declare whether it is an observation of one episode or a rule, in
  `recall_graph.claim`, and `recall.lessons.task_lessons` serves a rule as a rule only once enough
  distinct episodes support it and no later observation contradicts it. An observation reaches a
  task only when they share an instance key, and a memo without a valid claim is never served as a
  rule. An agent memory study (DejaVuBench, arXiv 2612.10884) found that task-specific notes and
  wrongly generalised rules were the memories that most often misled later tasks; this keeps the
  two apart. `remember` takes the claim as an optional argument ([API](docs/API.md)).
