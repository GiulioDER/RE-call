* Migration 0046 lets a tenant erase rewrite an observation and adds `recall_erase_tenant_facts`. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0046
  refuses to start. Then generate the controller role's grants again
  (`recall schema grants --role <role> --controller`) and apply them: without the new grant,
  `recall provenance erase --yes` through that role fails and erases nothing. The migration rewrites no
  row. A lite file needs no migration.
* Upgrade every client that can run `recall provenance erase` before the next tenant erase: an earlier
  version does not erase observations, and PostgreSQL refuses its erase only in part of the cases. For
  a lite file nothing refuses it, and a process started before the upgrade keeps running the old code,
  so stop such processes before you erase.
* A value that an earlier erase, a forget or a withdrawal already took out of the ledger can still be
  readable in an observation. Running the erase again does not remove it, because the ledger no longer
  holds a value to compare the observation with, and no command erases it. `recall observations list`
  prints every stored observation of the tenant with its value, removed and expired ones included, so
  you can check what is left.
