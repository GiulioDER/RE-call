* Passing a caller (`access_context`) without a `security_policy` to the Python search no longer
  turns off atomic rescue or the compiled graph step. A caller without a policy restricts nothing,
  yet the search treated it as restricted and skipped both steps. For Python applications that
  pass a caller without a policy and no source or other scope filter, results can change when
  either step is set to `active`. With `RECALL_ATOMIC_RESCUE_MODE=active`, such a search can now
  also raise `AtomicRescueArtifactError`, as it already did without a caller: when
  `RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT` is unset, or when the artifact is missing, damaged or built
  for another generation or calibration. `RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip` answers without
  the rescue in the second case, but not when the artifact root is unset. Searches with a policy
  are unchanged: both steps stay off for them.
