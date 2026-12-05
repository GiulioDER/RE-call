* `valid_from` and `valid_until` are read exactly as Validity Frontmatter 2.0 (not yet published)
  section 5.4 spells them, on every Python version. The reader handed the grammar to Python's own
  date parsers, whose accepted set changes between versions: on Python 3.12 it read 15 of the
  spec's 66 bound values wrongly and on 3.14 it read 12, accepting `2026-12-05/00:30:00Z` and a
  space before the offset, reading `2026-W49T00:30:00Z` as a Monday, and refusing `20261205`,
  `2026-W49-6`, `2026-2-1T00:30:00Z` and a lower case `t` or `z`. A date may now be unpadded
  (`2026-2-1`), basic (`20261205`) or an ISO week date (`2026-W49-6`); a time may be basic, drop
  its seconds or minutes, end the day as `24:00`, and carry a fraction after a full stop or a
  comma; the offset may be `z`, or carry seconds (`+01:00:30`). A date-time without an offset is
  still refused, and so is every value that names no real day or instant. A fraction finer than a
  microsecond rounds so the window never widens: a start up, an end down.
