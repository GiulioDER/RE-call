* `recall withdraw --help` and the `recall_withdraw` tool description state the rule for facts: each
  statement accepted on the withdrawn evidence alone is withdrawn, and a fact another memo still
  states stays current and can keep retiring the value it replaced. `recall_observe_fact` now says
  that only an unexpired observation refuses a claim.
