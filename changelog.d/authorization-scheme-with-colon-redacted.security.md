* The `secret` redaction rule reads `Authorization: Bearer: <credential>` and
  `Authorization: Bearer:<credential>` (a registered scheme written with a colon) as that scheme,
  so the credential is redacted whatever it looks like, a glued parameter list such as
  `Digest:username="alice", response="..."` included. Before, a credential that was not token
  shaped, such as a plain word, was stored as written.
* The failure signatures the Claude Code knowledge hook stores read an authorization header with
  the `secret` rule's own grammar. The hook kept a scheme list of its own that knew only `Bearer`
  and `Basic`, so a `Token`, `ApiKey` or `Digest` credential, or one after a scheme written with a
  colon, kept its value in the signature.
