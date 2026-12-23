* **RE-call Notes no longer tells Claude to leave a guessed reason unmarked in a note.** Asked to
  record that a release failed over a local-time date, `write-project-note` could invent how the
  date caused the failure and save it under **Why** as fact, with the caution only in the chat. The
  skill now fills **Why** only from the user's words, a file or observed output, writes "Not known
  yet." otherwise, and gives an unconfirmed explanation its own labelled line in the note.
