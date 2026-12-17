* A learned sparse vector is written only while its chunk still holds the text it was encoded from.
  A chunk id is a hash of path and ordinal, so a file edited, or erased, and indexed again puts new
  text under an old id. Weights encoded from the old text used to be written there, by a running
  encoder or by `scripts/load_sparse.py` from an artifact saved earlier, which left terms of
  replaced or erased text in the index and ranked the new chunk by them.
