* A red proof ledger row's `symbol` can name a module or class level assignment, such as a compiled
  pattern or a table of redaction rules, as well as a function or a `Class.method`. A proof that
  mutates a constant was refused as outside its symbol before, so it had to stay prose in the test
  docstring. CI's changed rows selection re-runs such a row when its own assignment changes, and
  not for an edit elsewhere in the file.
