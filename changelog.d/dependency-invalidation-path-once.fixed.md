* A dependency invalidation chain names each hop once. When the failing prerequisite lay two or
  more hops below a document, the chain that `recall_current_state` shows, and that a withheld
  search hit carries, repeated its first hops: `c.md`, `b.md`, `c.md`, `b.md`, `a.md`,
  `missing.md` instead of `c.md`, `b.md`, `a.md`, `missing.md`. A chain cut at the depth limit
  also repeated its last node. Which documents are invalidated, and why, is unchanged.
