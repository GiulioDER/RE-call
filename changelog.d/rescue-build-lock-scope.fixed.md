* Lite rescue builds count legacy artifact folders after releasing the publication lock.
  PostgreSQL rescue builds reuse one pinned store for lineage and the initial chunk scan, then
  close it before embedding views.
