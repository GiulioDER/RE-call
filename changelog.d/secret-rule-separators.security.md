* **The `secret` redaction rule reads more separators.** It now hides the value in `password := x`,
  `DB_PASSWORD ?= x`, `'password' => 'x'`, `password == "x"` and `password -> "x"`, which it left readable.
  After an arrow or `==` the value must be quoted or token shaped, so a sentence that maps one name to
  another stays. The decision ledger's review mode uses the same rule. The next index run redacts again the
  files a policy governs. A value sent to a hosted provider before this release should be rotated.
