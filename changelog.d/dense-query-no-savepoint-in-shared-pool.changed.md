* Dense and learned sparse searches over a shared connection pool apply their planner settings in
  the pool's tenant transaction instead of a nested savepoint, saving two database round trips per
  query.
