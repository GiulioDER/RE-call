* **On Windows, two Codex installs that run together no longer fail with `PermissionError`.** The installer's
  own lock wrote to its file before taking it, and Windows refuses that write while another install holds
  it. The installer now takes the same lock as the rest of setup: it waits up to 30 seconds, then says that
  the configuration is busy.
