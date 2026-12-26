* **The `secret` redaction rule reads more separators and command flags.** It now hides the value in
  `password := x`, `'password' => 'x'`, `password == "x"`, `password -> x`, a YAML block
  (`password: |`), a full-width `：` or `＝`, and after a flag (`--password x`, `"--token", "x"`),
  which it left readable. A placeholder (`--token <token>`), a shell variable (`--password $DB_PASS`)
  and prose about a flag stay. The redaction rules version is now 7, so the next index run redacts
  again the files a policy governs. A value sent to a hosted provider before this release should be
  rotated.
