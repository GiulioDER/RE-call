* The serving schema check now refuses a database whose fact materialization outbox has lost the
  trigger that keeps event snapshots immutable, or has it disabled. It also refuses that trigger,
  and the other fact and supersession triggers it checks, when they fire only on a replica. Before,
  such a database reported compatible although a role with UPDATE could rewrite a snapshot.
