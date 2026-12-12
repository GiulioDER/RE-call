* Erasing a tenant's data now scrubs the sparse vectors of exactly the chunks its DELETE removed.
  A chunk written while the erasure ran was deleted with the rest, but its sparse term weights
  stayed behind, so the erasure was incomplete.
