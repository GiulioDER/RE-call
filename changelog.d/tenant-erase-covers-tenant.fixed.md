* On PostgreSQL, the function that applies `recall provenance erase --yes` now checks that the erase
  covers the whole tenant. It refuses one that leaves a fact value, an evidence card, or a validity
  window kept on an erased fact, or that does not delete the replay receipts. Before, it took the
  caller's word. When it refuses, nothing is erased: run the erase again.
