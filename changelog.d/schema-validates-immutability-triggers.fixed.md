* The serving schema check now refuses a database where a trigger that protects a permanent record
  is missing, disabled or fires only on a replica: the fact ledger, evidence cards, deletion from
  the fact materialization outbox, published calibrations and calibration query sets. Before, such
  a database reported compatible although those records could be rewritten or deleted.
