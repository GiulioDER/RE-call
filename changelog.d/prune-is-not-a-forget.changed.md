* **The security model says what an index run removes, and what it leaves.** Indexing a folder
  removes the rows of files gone from disk, whether or not the source policy grants the caller the
  `erasure` purpose. The document used to say this erases the memo. It does not: fact values, evidence
  cards and cached vectors can remain. `recall forget` erases them, and must run while the rows are
  still indexed to reach the cached vectors. No behavior changed.
