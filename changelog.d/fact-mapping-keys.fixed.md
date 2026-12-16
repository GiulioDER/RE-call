* Facts and evidence cards refuse a mapping key that JSON stores under another spelling (`True`,
  `False`, `None` and non finite numbers) and two keys that become the same string, such as `1` and
  `"1"`. Such a fact could be accepted under an id its stored form does not reproduce, after which
  reads of the tenant's ledger failed, and colliding keys gave different values one fact id.
  Claims read from JSON have string keys and are not affected. `recall_observe_fact` now answers
  `recorded: false` for a probe whose parsed value cannot be stored: a non finite number or invalid
  Unicode raised an error before, and a value with two keys of one canonical spelling was stored
  with one of the two left out.
