* The write-time hook no longer starts a second relay helper when it cannot read the state of the
  first. On Windows a read fails while another process replaces the file, and the hook took that for
  no helper at all. It now reports the relay as unavailable, and hooks that wait for a helper to
  start read its state under the lock its writers hold, so their reads no longer make the helper's
  own write fail.
