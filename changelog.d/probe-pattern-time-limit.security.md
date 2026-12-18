* A probe's `regex` or `number` pattern is matched in a child process that is killed after
  5 seconds, the start of the process included, and the observation is then refused with nothing
  recorded. Before, the pattern ran inside the server, where one that backtracks held the
  interpreter lock and stopped the whole server for as long as it ran. Each such observation now
  costs the start of that process, about 0.1 s. A server that dies while a pattern matches no
  longer leaves the match running, and on Windows a command probe's processes now die with the
  server too.
