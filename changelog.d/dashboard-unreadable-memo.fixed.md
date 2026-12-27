* The dashboard no longer fails when a memo supersedes or links to another one that exists but
  cannot be read, for example because another program holds it locked. The home page, the graph, the
  health page and the memo reader raised `KeyError`; they now show the rest without the unreadable
  memo and the links to it. The health page reports that memo as `unreadable-file`, and the home
  page counts it among the problems.
