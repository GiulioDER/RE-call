* **The `secret` redaction rule hides bare tokens and private keys.** An AWS key id, a GitHub,
  Anthropic, OpenAI, Voyage, Slack, Google, Stripe, npm or PyPI token, a JWT or a PEM private key
  written with no label beside it was stored as it was, so search could return it and it could reach a
  hosted embedder. The rule now reads the token shapes the upload screen already refuses, and hides a
  JWT with its signature and a private key with its body. The `phone` rule no longer hides digits
  inside such a token, which left the rest of it readable when `phone` ran first. Documented examples
  such as `AKIAIOSFODNN7EXAMPLE` stay. The redaction rules version is now 6, so the next index run
  redacts again the files a policy governs. A token sent to a hosted provider before this release
  should be rotated.
