* **A search hit can carry the real dates behind "yesterday" or "two months ago".** Set
  `RECALL_RELATIVE_DATES=1` and state the day a memo was written or spoken as `said_at` in its front
  matter. Search, evidence, related evidence, `recall search` and the LangChain and LlamaIndex
  adapters then show the dates beside the text, marked as worked out by RE-call. The stored
  text, ranking, verdicts and citations do not change, and a phrase that could be read another way gets
  no date. English only, off by default. See [Relative dates](docs/API.md#relative-dates).
