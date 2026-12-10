* `RECALL_RETRIEVAL_PLANS_JSON` now stops the server at startup when `version` is `true` or
  `1.0`, or when a route without a rescue tenant sets `rescue_limit` to `false`. Each compared
  equal to the integer it stood in for, so the configuration was accepted against what
  [the environment reference](docs/ENVIRONMENT.md) says.
