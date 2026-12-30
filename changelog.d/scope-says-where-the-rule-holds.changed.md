* `recall_remember` refuses a `scope` that opens with an exception, such as "Except when X" or
  "Exception to rule 4: X", and says to write where the rule holds first: "Applies in every case
  except when X". A reader can take an exception alone for the place where the rule holds. A
  `scope:` line written by hand in that form is still served, and indexing logs a warning that
  names the file when the file is new, changed or rebuilt. An unchanged file that indexing
  skips or reuses gives no warning. The memo writing skills give the same rule.
