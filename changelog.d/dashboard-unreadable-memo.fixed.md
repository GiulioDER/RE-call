* The dashboard no longer fails when a memo supersedes or links to another one that exists but
  cannot be read, for example because another program holds it locked. The home page, the graph, the
  health page and the memo reader raised `KeyError`; they now leave out the unreadable memo and the
  links to it, and show the rest.
