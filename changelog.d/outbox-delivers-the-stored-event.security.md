* A delivery pass (`MaterializationRecovery`) no longer sends an evidence card that was erased after the
  pass claimed its event. When two memos support a fact and one is forgotten, the event stays and only
  that memo's card is erased, but the pass still delivered the copy it had claimed, with every fact that
  memo stated. Each event is now read from the outbox again just before it is delivered, and one whose
  lease the pass no longer holds is skipped. The event being delivered at the moment of the erase may
  still arrive as it was. **An outbox of your own must add `leased_event(event_id, lease_token)`**,
  which returns the event as stored now, or None when that token holds no lease on it, and must give
  each claimed event a `lease_token`; `MaterializationRecovery` refuses one that does not: see [the
  guide](docs/PROVENANCE_CONTROLLER.md).
