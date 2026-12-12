* A filtered dense search now returns its rows in ascending distance order, ties broken by
  root-relative file, then ordinal, then id, as lexical search breaks them.
  Under the default `hnsw.iterative_scan = relaxed_order` the HNSW walk may return rows slightly
  out of order, and fusion ranks by position, so a misordered row got the wrong weight. The walk
  now runs in a materialized subquery and its rows are sorted by distance outside it, as pgvector
  recommends; recall is unchanged.
