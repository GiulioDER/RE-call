* The prompt hook no longer tells the agent to follow a note that seems to settle the question. It
  matches notes by keyword, without the trust check, so a planted or outdated note could steer the
  agent with the hook's own authority. It now says the notes are quoted data, and asks the agent to
  open the file and check it before using it. The write-time hook labels its notes the same way.
* A line break or a hidden direction character in a note's name or summary can no longer start a line
  that reads as the hook's own text.
