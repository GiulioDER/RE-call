* **An observation of a text value reads back as that text on PostgreSQL.** The stored value was
  parsed as JSON a second time when it was read. One observed text such as `active` or `2.4.1` made
  `recall_current_facts` and `recall observations list` and `remove` fail for the whole tenant, and
  `3.10` read back as the number 3.1. Stored observations were correct and need no repair.
