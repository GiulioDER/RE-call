* Validity timestamps normalize their offset before applying the UTC clock limits. Supersession
  windows with no supported instant stay inactive, and a relation with one supported instant
  survives a graph rebuild. Lite proposals recognize the same memo dates as indexing. A retry
  can recover a legacy memo receipt when the request and published bytes still match.
