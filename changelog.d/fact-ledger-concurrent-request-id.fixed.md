* Two fact applications or refusals sent at once under one request id are now answered as if one had
  followed the other. On PostgreSQL both could miss the other's event, and the second failed with
  `LEDGER_UNAVAILABLE`, which invites a retry, instead of `REQUEST_ID_REUSED` or the recorded event.
  Nothing wrong was stored.
