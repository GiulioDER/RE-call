* A probe registry entry that holds a setting its kind or its parser does not use (`path` on a
  command probe, `argv` on a file probe, `pattern` for `exact` or `json_pointer`, `pointer` for any
  parser but `json_pointer`) is refused, also when the setting is empty, and the error names the
  entry, the setting and the kind or parser. Before, the setting was ignored, so the probe measured
  something other than its author meant. One such entry refuses the whole registry, so a registry
  that loaded before may now be refused: remove the setting the error names, or change the kind or
  parser to the one that uses it.
