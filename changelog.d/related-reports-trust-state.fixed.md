* `recall_related` now reports the trust state of its answer, as `recall_search` does. Under a
  non-strict trust policy with no usable calibration it returned no items and a `rejected_count` of
  every candidate, which read as a gate that ran and rejected them all; the gate had not run. It now
  returns `trust_state: "degraded"` with the `failure_code` (for example `CALIBRATION_MISSING`) and
  counts no candidate it never judged as rejected. Items kept under a calibration that is not
  certified for the generation now carry `degraded` too. A strict server still refuses. The same
  two fields are on `recall.related.RelatedEvidenceResult`.
