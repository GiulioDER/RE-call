* On a lite store, a memo whose `recall_graph` metadata holds an escaped lone surrogate (`"\ud800"`) no
  longer fails every search and evidence call that returns it. Such a fact is skipped like any other
  malformed fact, and a link that holds one leaves only that memo without an evidence card. PostgreSQL
  refuses such a memo when it is indexed.
