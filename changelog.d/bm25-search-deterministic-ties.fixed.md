* The BM25 baseline's `search` now orders tied chunks by id, as its index does, so two runs give
  the same ranking. It sorted by score alone, so chunks with equal scores kept the order the store
  returned the rows in, and the evaluation harness's BM25 arm could report a different second
  result for the same question between runs. A store that yields one chunk id twice is now refused,
  since a ranking that breaks ties by id needs the ids to be unique.
