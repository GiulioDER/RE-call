* In `recall.lessons` a superseded observation no longer supports a rule, and no longer contests one
  once its chain of corrections reaches a valid one that nothing supersedes at that time. A
  correction since forgotten or pruned counts; a withdrawn one does not. Before, a rule stayed
  `established` after one of its episodes was corrected to a failure, and stayed `contested` after
  the failure that contested it was corrected to a pass. Failures that only supersede each other
  still contest the rule. To keep support from a corrected episode, a rule's `evidence` must name
  the replacement memo.
