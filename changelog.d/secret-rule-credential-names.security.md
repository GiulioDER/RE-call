* **The `secret` redaction rule reads the credential names in common use.** `Pwd`, `accessToken`,
  `clientSecret`, npm's `_authToken`, `passwords`, `DB_PASSWORD_2`, `passphrase`, `access_key`,
  `AccountKey`, `DB_PASS`, `secret_key_base`, `Db__Password` and `AWS Secret Access Key` were not
  credential names to the rule, so their values stayed readable in search and could reach a hosted
  embedder. The rule does not recognize every credential name. It reads the name, not the meaning of
  the value: a setting whose name ends in a word such as `token` or `secret` can be hidden, name and
  value, although it holds no secret (`mountServiceToken: false`, `existingSecret: my-app`), while
  `tokenCount: 5` and `secretName: my-app` stay. A directory after `PWD` stays when it
  is written as a path or as a variable such as `$HOME` (`PWD=/a/path`, `PWD=$HOME`, `pwd: .`). A
  lower-case variable stays only in braces or with a name that ends in `dir`, `cwd`, `pwd`, `path`,
  `root` or `home`. A bare relative name such as `pwd: src/app` is hidden. `pass: 12`, `tokens: 512`
  and `token1:` stay as they are. A quoted credential name that is itself a label now ends the value
  before it, after the older names such as `password` too, so the value it names is hidden. An
  ordinary quoted label does not. The decision ledger's review mode uses the same rule, so it now
  withholds a query that holds one of these names followed by `:` or `=` and a value. The redaction
  rules version goes from 3 to 5 in this release, so the next index run redacts again the files a
  policy governs. A value sent to a hosted provider before this release should be rotated.
