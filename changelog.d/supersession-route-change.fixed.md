* `recall-enterprise cutover` and `recall-enterprise set-route` now carry a tenant's supersession
  standing to the generation they promote. Each generation kept its own holds, approvals and records
  of removed notes, so a cutover to a table built apart from the served one, or a rollback, could put
  a waiting `supersedes:` declaration into effect with no approval, put an approved one back on hold,
  or serve again what a forgotten note had retired. The carry runs in the transaction that moves the
  route. [The security model](docs/SECURITY_MODEL.md) lists what it does not cover.
