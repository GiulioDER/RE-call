* Fact deliveries that keep failing no longer block newer ones. Every `MaterializationRecovery` pass
  claimed the oldest undelivered events, so once as many events as the pass limit failed for good,
  nothing queued after them was ever delivered. All three materialization outboxes now claim the
  least attempted events first, and the oldest first among equals.
