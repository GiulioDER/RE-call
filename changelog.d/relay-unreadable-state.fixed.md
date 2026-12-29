* The write-time hook no longer starts a second relay helper when it cannot read the state file of
  the first. On Windows another program, such as an antivirus scanner or a backup, can hold that
  file for a moment, and the hook took the failed read for no helper at all. It now tries again for
  up to about half a second. If the file stays unreadable, the hook adds no memories to that tool
  call and stands down for its usual cooldown (`cooldown_seconds`, 300 by default), so write-time
  memory is silent until the cooldown ends.
* Hooks that wait for a relay helper to start now read its state under the lock its writers hold. On
  Windows their reads could make the helper's own write fail. A lock file that Windows is still
  deleting now counts as held. If Windows refuses to create the lock file and none is there, the
  hook gives up after about half a second, so a directory it may not write to does not use up the
  whole wait.
