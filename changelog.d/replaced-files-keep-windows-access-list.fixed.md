* Replacing an existing file through RE-call on Windows keeps its access list. `recall lint --fix
  --apply`, a reviewed promotion, a memo edit and an update of Claude Code's settings gave the file
  its folder's permissions, so a file restricted to its owner became readable by everyone the folder
  admits. A published manifest lost its access list too. If the list cannot be kept, or does not
  allow the replacement, the write is refused and the file is left as it was.
