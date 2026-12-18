* A stored fact event whose superseded ids or evidence cards are not a JSON list is refused, as a
  damaged fact already was, instead of being read as holding none. RE-call never writes such a row.
