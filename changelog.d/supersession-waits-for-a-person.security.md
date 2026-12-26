* A `supersedes:` declaration that arrives through the MCP tools `recall_ingest` or `recall_index` no
  longer retires another memory by itself. It is stored, and it takes effect when a person approves
  it, with `recall supersession approve` or, over private stdio, in the dialog the new tool
  `recall_approve_supersession` opens. Over authenticated HTTP the tool points to the command. An
  outside test (issue 882) had shown that a planted note could retire a true one through
  either tool. While a declaration waits, both memories are served, and `recall_search` and
  `recall_evidence` list the pair in `held_supersessions`. This covers those two tools only: a note
  an agent writes straight into the memory folder still takes effect when the folder refresh or
  `recall index` picks it up, so a default Lite install, whose agent can usually write files, gains
  little. [The security model](docs/SECURITY_MODEL.md) states the limits.
