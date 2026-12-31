* **The `secret` redaction rule reads more separators and command flags.** It now hides the value in
  `password := x`, `'password' => 'x'`, `password == "x"`, `password -> "x"`, a full-width `：` or `＝`,
  every line of a YAML block (`password: |`), and after a flag (`--password "x"`, `--password hunter2`,
  `"--token", "x"`), which it left readable. After an arrow or `==` the value must be quoted or token
  shaped. After a flag an unquoted value must hold a digit or a symbol, or be 24 characters or longer,
  so a sentence about a flag stays, and so does a password made only of letters. The decision ledger's
  review mode uses the same rule. The next index run redacts again the files a policy governs. A value
  sent to a hosted provider before this release should be rotated.
