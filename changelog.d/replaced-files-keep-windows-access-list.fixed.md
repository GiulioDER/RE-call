* On Windows, these keep the access list of a file they replace: `recall lint --fix --apply`, a
  reviewed promotion, a memo edit, a Claude Code settings update and `recall manifest create`. The
  first four gave the file its folder's permissions, so a file restricted to its owner became
  readable by everyone the folder admits. A manifest lost its list too. If the list cannot be
  kept, forbids the replacement or differs when it is read again after the content is written, the
  write is refused and the file is left as it was.
