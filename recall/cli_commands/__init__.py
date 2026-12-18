"""Command families for the `recall` CLI.

Each module registers one family of subcommands on the root parser (`register(sub)`) and owns
the handlers those parsers dispatch to via `set_defaults(func=...)`. `recall.cli` builds the
root parser and keeps the DSN security gating. The Lite command imports `StoreGiven` from
`recall.cli` during registration.
"""

#: What erased values leave behind in PostgreSQL, as the "Data erasure" row of docs/PRODUCTION.md
#: states; the help and refusals of `recall forget` and `recall provenance erase` quote it.
PG_DEAD_ROW_VERSIONS = (
    "dead row versions stay in the table files until the tables are rewritten "
    "(`recall schema compact` on PostgreSQL 19 or later, else the operator)"
)

EXIT_OK, EXIT_FAILED, EXIT_BUSY, EXIT_ABSTAINED, EXIT_REFUSED, EXIT_OUT_OF_SCOPE = 0, 1, 3, 4, 5, 6
