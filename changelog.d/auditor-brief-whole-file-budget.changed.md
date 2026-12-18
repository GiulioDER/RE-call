* The auditor brief renderer takes `whole_files`, the number of whole files a scope names. For a
  whole-file scope it shows every matching bug, with a character budget of 4000 per scoped file,
  where a fixed cap of five bugs had dropped the rest without a word. Lessons keep their cap of
  three, and the hook and a diff scope (`whole_files` 0) are unchanged.
* When a whole-file brief still runs out of room, it keeps the most severe bugs first (P1, then P2,
  then P3, then a bug with no severity), and the newest within a severity, rather than the first by
  id.
