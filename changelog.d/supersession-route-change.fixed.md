* `recall-enterprise cutover` and `recall-enterprise set-route` now carry a tenant's supersession
  standing to the generation they promote. Each generation kept its own holds, approvals and records
  of removed notes, so a cutover to a table built apart from the served one, or a rollback, could put
  a waiting `supersedes:` declaration into effect with no approval, put an approved one back on hold,
  or serve again what a forgotten note had retired. The carry runs in the transaction that moves the
  route. An index run in flight on either table could undo it, so both commands now wait up to 20
  seconds per table for such a run, then refuse, name what holds the table and leave the route as it
  was. An approval that holds the table is named as an approval. A run started with `RECALL_INDEX_ALLOW_CONCURRENT` is not seen. [The security model](docs/SECURITY_MODEL.md) lists what it does not cover.
