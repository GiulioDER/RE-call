* A release that widens a source policy redaction rule now re-indexes the files the policy governs, in
  `recall index`, a generation build and a lite refresh, so text stored under the older rule is
  redacted again. The redaction rules version was folded only into a digest no reuse check read, so
  every path skipped or reused such a file unchanged and its chunks kept whatever credential or
  phone number the older rule missed. Upgrading re-indexes every file under a source policy once;
  served chunks stay readable until then.
