* Search and evidence responses carry `answer_check`. An answer is `unconfirmed` when its
  in-vocabulary near-miss coverage is provisional or unavailable and no judge said `stated`.
  A new user's certified store answered "what is the Kafka consumer group lag alert threshold?"
  with an `ok` hit from the wrong
  memo, and nothing said that answer was less sure than any other. The MCP `advice` now says so, and
  `recall search` prints `UNCONFIRMED` and each `ok` hit as `ok?`. Verdicts and citable hits are
  unchanged.
