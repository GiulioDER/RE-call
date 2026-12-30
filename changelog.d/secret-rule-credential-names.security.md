* **The `secret` redaction rule reads the credential names in common use.** `Pwd`, `accessToken`,
  `clientSecret`, npm's `_authToken`, `passwords`, `DB_PASSWORD_2`, `passphrase`, `access_key`,
  `AccountKey`, `DB_PASS`, `secret_key_base`, `Db__Password` and `AWS Secret Access Key` were not
  credential names to the rule, so their values stayed readable in search and could reach a hosted
  embedder. The rule does not recognize every credential name. `PWD=/a/path` and other forms of a
  directory after `PWD`, `pass: 12`, `tokens: 512` and `token1:` stay as they are. A quoted label that
  directly follows a value is now read as a label, after the older names such as `password` too, so
  the value it names is hidden. The redaction rules version is now 5, so the next index run redacts
  again the files a policy governs. A value sent to a hosted provider before this release should be
  rotated.
