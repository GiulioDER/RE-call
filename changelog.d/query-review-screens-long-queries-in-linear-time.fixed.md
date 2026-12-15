* Query review mode now screens a query in time proportional to its length. Before, a long run
  such as `a.a.a.` made the credential, URL and email patterns rescan the rest of the run from
  each character, so one 32,768 character query, the longest `query-review import` accepts, could
  take about ten seconds. The faster scan withholds and redacts the same text.
