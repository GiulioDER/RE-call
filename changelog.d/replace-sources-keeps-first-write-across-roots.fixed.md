* Re-indexing a changed file of a declared project from a different root (another machine, or a
  moved checkout) no longer resets its chunks' first write to now. The old rows are matched by
  their root-relative file and ordinal, so supersession dates and as-of replays keep the date the
  memory was first indexed. The lite store follows the same rule.
