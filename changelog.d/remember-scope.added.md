* An agent can say where a fact's rule applies when it saves one: `recall_remember` takes an optional
  `scope`, at most 500 characters on one line (counted after trimming), and writes it as the memo's
  [`scope:` line](docs/API.md#memo-scope), so later searches return it with the memo as `rule_scope`. A
  scope with a line break or a control character, or one that exceeds the limit after trimming, is
  refused with the reason and nothing is written. A call without one writes the same memo as before. The Hermes and
  OpenCode plugins offer the parameter, and Hermes's write approval shows it.
