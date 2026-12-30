* The Claude Code hook uninstaller reports failure when it cannot confirm that the write-time
  relays stopped and can recheck pending shutdowns when run again. It knows a relay by its
  saved process ID, so in rare cases it can miss one that is still closing, or keep reporting a
  failure when another program has been given the same ID; the guide describes both.
