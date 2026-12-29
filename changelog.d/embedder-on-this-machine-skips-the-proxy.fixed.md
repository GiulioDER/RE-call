* The OpenAI-compatible embedder no longer sends requests for a server on this machine through the
  proxy named by `HTTP_PROXY` or `HTTPS_PROXY`, where the memo text could be read. They go straight
  to the server, and a redirect from it is not followed: set the base URL to the final address. A
  hosted embedder still uses `HTTPS_PROXY`.
* When the embedder refuses a base URL that does not parse, the error and its traceback no longer
  repeat any part of that URL, which could include a password written in it.
