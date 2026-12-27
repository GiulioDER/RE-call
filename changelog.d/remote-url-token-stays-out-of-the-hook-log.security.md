* The auditor brief hook no longer writes part of a git remote URL to its log. When the `origin` URL
  did not parse, the log line repeated the text before the host, which could include a token stored
  in the URL. The hook now logs that the remote names no repository and leaves the prompt unchanged.
