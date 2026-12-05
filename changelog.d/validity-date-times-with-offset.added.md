* `valid_from` and `valid_until` accept a date-time with its offset, such as
  `2026-12-05T00:30:00+01:00`, as well as a date. A date-time means exactly that instant; a date
  keeps its meaning, a UTC calendar day. A writer that holds an instant, such as an issue's creation
  time, had to cut it to a calendar day, and a day cut in a zone ahead of UTC is read as starting
  up to 14 hours later: a decision recorded just after local midnight did not supersede its
  predecessor until midnight UTC. A date-time without an offset is refused, as a malformed date
  is (`recall lint`, the indexer, and `invalid_metadata` at search), because reading it in UTC
  would guess the author's zone. The front matter, the reasoning graph's relations and the graph
  expansion now read these values with one function, so a relation time without an offset, which
  they used to read as UTC, is refused too. `recall_remember` takes the same values, and the
  prompt hook shows a date-time `valid_from` as the reader's calendar day. Both forms are read as
  Validity Frontmatter 1.1 spells them, and nothing else: a zero padded `YYYY-MM-DD`, or
  `YYYY-MM-DDThh:mm:ss` with an optional fraction and `Z` or `+hh:mm`. A space for `T`, an
  offset such as `+0100`, a time without seconds, and an unpadded date such as `2026-9-30`,
  which was read as 30 September until now, are refused, so every reader accepts the same set.
  A fraction finer than a microsecond rounds so the window never widens. The reasoning graph's
  schema version advances with this change, so a graph built before it keeps serving and asks
  for `recall graph rebuild`.
