* `CalibrationArtifactV2` converts overflow in external carry forward numbers into a named
  validation refusal and rejects cumulative deltas smaller than their current step. Generation
  garbage collection removes labelled query sets only after their last calibration reference is
  gone.
* BREAKING: answerability judge mode `admit` is rejected. A judge can annotate support or, in
  `gate` mode, withhold confident hits on a `not_stated` verdict; it cannot promote a
  `low_confidence` hit to `ok`.
