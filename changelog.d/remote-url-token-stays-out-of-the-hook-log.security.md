* When the `origin` remote URL did not parse, the parser error could repeat part of the URL in the
  auditor brief hook log, including a stored token. The hook now logs that the remote names no
  repository and leaves the prompt unchanged.
