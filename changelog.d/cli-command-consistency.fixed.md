* Schema commands validate the connection they use and explain how to generate grants for separate
  serving and controller roles. Quickstart serializes provisioning and removal for the same Compose
  file and explains where to find plugin connection settings. Verified fix selection accepts a
  legacy PostgreSQL read snapshot. Enterprise retirement warns that it affects the whole database
  and refuses when the named tenant still has pending migration events for the generation.
* Enterprise status reads the registry, migration ledger, route and pending event count from one
  snapshot so concurrent routing changes cannot mix versions in the report.
* Quickstart uses a unique Compose project for each stack and pins its operations to a local
  Docker engine. It records the project and engine before provisioning. Earlier or unreadable
  Compose files stay in place for manual recovery.
