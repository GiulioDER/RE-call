* **An observation on PostgreSQL keeps its numbers as they were measured.** jsonb rewrites a float of
  `1e16` or more as an integer and drops the sign of `-0.0`. An observation with such a number in its
  context refuted nothing, and one with it inside a list or object refuted a fact stating the
  measured value. The original text is now stored beside such data, as the fact ledger does. An
  observation stored before this release keeps the altered number: run its probe again.
