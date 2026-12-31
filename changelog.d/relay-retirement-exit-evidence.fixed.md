* Background shutdown of a Claude Code write-time relay saves its known process ID separately
  from the stop signal. Uninstall can confirm exit even after an older helper removes that signal.
  Detached relays also check and remove records for confirmed exits after closing.
