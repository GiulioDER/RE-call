* A supersession cycle's graph diagnostic now has the same id, edge order and message however the
  graph walk reaches it. The diagnostic was built from the cycle as the depth first walk entered
  it, so adding an unrelated file that sorted earlier and led the walk into another member of the
  cycle changed the diagnostic's id, the order of its edges and the member list in its message,
  and the id was hashed from a different member than the diagnostic's own reference. It is now
  built entirely from the cycle's canonical rotation.
