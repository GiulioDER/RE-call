* **On Windows, two hooks that start together no longer fail on a new lock file.** The first use of a hook
  lock wrote to its file before taking the lock, and Windows refuses that write once another process holds
  it. A hosted sign-in refresh could then fail with `PermissionError` instead of waiting for the other one.
