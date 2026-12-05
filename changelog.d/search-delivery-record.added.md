* MCP search, MCP evidence and the CLI search listing log which candidates were observed, what
  the response returned and why items or originals stayed back. Set `RECALL_LOG_FORMAT=json`
  to read the delivery payload. It uses chunk ID and query hashes, scores, reasons and content
  digests. `EvidenceBundle.excluded` names the hits the builder excluded and the step responsible.
