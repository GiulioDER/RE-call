* The dashboard no longer fails when a memo supersedes or links to another one that exists but
  cannot be read, for example because another program holds it locked. The home page, the graph, the
  health page and the memo reader raised `KeyError`; they now open. The graph, and the memo reader's
  lists of related memos, leave out the unreadable memo. The health page reports it as
  `unreadable-file`, and the home page counts it among the problems. Opening it in the memo reader
  says that it cannot be read, and why. A link to it in another memo's text opens that answer when it
  gives the path from that memo, `.md` included, or when no other memo has the same file name.
  Otherwise the link opens nothing.
