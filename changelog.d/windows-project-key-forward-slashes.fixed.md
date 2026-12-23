* On Windows, `recall setup` and `recall setup --lite` now register the server where Claude Code looks
  for it when the project was never opened in Claude Code. Setup wrote the project's path with
  backslashes and reported `registered recall-memory`, but Claude Code reads the path with forward
  slashes, so `claude mcp list` showed no server. If you were affected, run setup again.
* When Claude Code has never been opened and so has no configuration file, setup now says what to do:
  open Claude Code once, then run setup again.
