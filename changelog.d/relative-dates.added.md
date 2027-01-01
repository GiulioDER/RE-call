* **A search hit can carry the real dates behind "yesterday" or "two months ago".** Set
  `RECALL_RELATIVE_DATES=1` and state the day a memo was written or spoken as `said_at` in its front
  matter. Search, evidence, related evidence, `recall search` and the LangChain and LlamaIndex
  adapters then show the dates beside the text, marked as worked out by RE-call. The stored
  text, ranking, verdicts and citations do not change. A phrase gets a date only when its sentence holds
  no other sign of time, so many right dates are left out, and a wrong one can still be shown in the cases
  the documentation names. A count such as "three days ago" is marked approximate, because people round.
  English only, off by default. See [Relative dates](docs/API.md#relative-dates).
