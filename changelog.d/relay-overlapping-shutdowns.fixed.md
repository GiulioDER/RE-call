* Claude Code hook uninstall now requests shutdown of the current write-time relay even when
  an older relay for the same session is still stopping. Uninstall retains each exit record
  until it confirms that helper has stopped.
