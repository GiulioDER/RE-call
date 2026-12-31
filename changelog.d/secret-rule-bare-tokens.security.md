* **The `secret` redaction rule hides bare tokens and PEM private keys.** An AWS key id, a GitHub,
  Anthropic, OpenAI, Voyage, Slack, Google, Stripe, npm or PyPI token, a JWT or a PEM private key
  written with no label beside it was stored as it was, so search could return it and it could reach a
  hosted embedder. The rule now reads the token shapes the upload screen already refuses. For Slack
  those start with `xoxa-`, `xoxb-`, `xoxp-`, `xoxr-` or `xoxs-`, for Google with `AIza` and for Stripe
  with `sk_live_`; their other token types stay readable without a label. A token inside or beside
  markup is not recognized in every spelling. A JWT goes with its signature, and a private key in its
  usual form with its body when its first and last line stand in the same piece of text. A key cut
  before its last line, or split when a document is divided into blocks, can stay readable in part or
  whole. Documented examples such as `AKIAIOSFODNN7EXAMPLE` stay. A token with other text attached to
  it or that looks like an example, a signed token in a less common form, and a private key in a format
  other than PEM can stay readable. A text that quotes both the first and
  the last line of a private key loses what stands between them when that holds 16 or more letters,
  digits, `+`, `/` or `=` in a row, such as a long function name, however far apart the two lines
  are. When a first line has no last line, runs of 16 or more of these characters that directly
  follow it, also past line breaks and blank lines, are hidden too, ordinary text such as part of a
  path or a long word included. A name with 32 or more letters, digits, `-` and `_` after `sk-` or
  `pa-` (24 or more after `sk-ant-`) can be replaced too, because keys of this shape can look like
  names. The prefix also counts after a hyphen inside a longer name, but not directly after a letter
  or a digit. This holds inside a web address or a file name as well:
  `sk-learn-pipeline-with-custom-transformers-guide.md` becomes `[REDACTED:secret].md`. Only the
  stored copy is affected, never the memo file. The next index run redacts again the files a policy
  governs. A token sent to a hosted provider before this release should be rotated.
