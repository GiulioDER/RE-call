* Graph first query construction now decides which entity a query names by the entity resolver's
  rules, so a label two entities share no longer nominates both, and the query is normalized once
  rather than once per label of every entity.
