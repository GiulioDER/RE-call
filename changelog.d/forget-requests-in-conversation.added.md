* **A user can ask, in the conversation being stored, for something to be forgotten.** With
  `RECALL_FORGET_REQUESTS=1`, "forget what I told you about my walnut allergy" hides the matching earlier
  memories from every search, listing, graph and hook at once, until a person decides. Only a message the
  application marks as the user's counts, the words are read by fixed rules with no model call, and nothing
  is erased without a person's yes: `recall forget-requests` lists, confirms and dismisses requests, and the
  MCP tool `recall_request_forget` asks in the client's dialog. An answer related to a hidden memory says that
  something was asked to be forgotten, without naming it. Off by default. See the forget requests section of
  `docs/API.md` for what it does not catch.
