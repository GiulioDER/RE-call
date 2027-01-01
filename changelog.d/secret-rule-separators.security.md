* **The `secret` redaction rule reads more separators.** It now hides the value in `password := x`,
  `DB_PASSWORD ?= x` and `'password' => 'x'`, which it left readable. After `=>` and a blank only a
  quoted value counts, so the body of `token => f(x)` stays. The decision ledger's review mode uses
  the same rule. The next index run redacts again the files a policy governs. A value sent to a
  hosted provider before this release should be rotated.
