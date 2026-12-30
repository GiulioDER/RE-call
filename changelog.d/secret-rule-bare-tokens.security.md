* **The `secret` redaction rule hides bare tokens and private keys.** An AWS key id, a GitHub,
  Anthropic, OpenAI, Voyage, Slack, Google, Stripe, npm or PyPI token, a JWT or a PEM private key
  written with no label beside it was stored as it was, so search could return it and it could reach a
  hosted embedder. The rule now reads the token shapes the upload screen already refuses, and hides a
  JWT with its signature and a private key with its body. Documented examples such as
  `AKIAIOSFODNN7EXAMPLE` stay. A text that quotes both the first and the last line of a private key
  loses what stands between them when that holds 16 or more letters, digits, `+`, `/` or `=` in a row,
  such as a long function name, however far apart the two lines are. Only the stored copy is affected,
  never the memo file. The next index run redacts again the files a policy governs. A token sent to a
  hosted provider before this release should be rotated.
