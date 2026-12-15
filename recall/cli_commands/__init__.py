"""Command families for the `recall` CLI.

Each module registers one family of subcommands on the root parser (`register(sub)`) and owns
the handlers those parsers dispatch to via `set_defaults(func=...)`. `recall.cli` builds the
root parser and keeps the DSN security gating. The Lite command imports `StoreGiven` from
`recall.cli` during registration.
"""

EXIT_OK, EXIT_FAILED, EXIT_BUSY, EXIT_ABSTAINED, EXIT_REFUSED, EXIT_OUT_OF_SCOPE = 0, 1, 3, 4, 5, 6
