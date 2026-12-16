* A value superseded by a memo that was forgotten and then withdrawn is listed as current again,
  whatever order the ledger holds the two events in. When the withdrawal sorted before the assertion
  it names (a clock that stepped back, or two writers whose clocks differ), a rebuild of the
  materialized tables, which erasing a forgotten value also runs, could file it under no key and
  keep the older value hidden, while a replay of the ledger listed it.
  Tables written by an older build keep their rows: once every writer runs this version, run
  `recall provenance rebuild` once per tenant, as the upgrade notes describe.
