* `recall_search` no longer waits without limit on the existence check of an image original. The
  checks of one response share a one second deadline, and an original whose check does not
  finish in time goes out as its caption, recorded `media_unchecked`. A stalled probe also
  leaves the server free to exit.
