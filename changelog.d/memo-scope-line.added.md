* A memo can say where its rule applies: add one `scope:` line to its front matter. The text is
  stored on every chunk of the memo and returned with every search hit from it, whichever chunk
  matched, so a rule arrives with the limit its author stated. It is `rule_scope` in the
  `recall_search` answer (null when absent, left out of the compact assistant answer), a line under
  the hit in `recall search` and in the OpenCode and Hermes plugins, and metadata in the LangChain
  and LlamaIndex adapters. It changes no ranking, verdict, confidence, chunk text or vector. A bad
  line is left out with a warning that names the file and the reason, and the memo is still indexed.
  See [Memo scope](docs/API.md#memo-scope).
