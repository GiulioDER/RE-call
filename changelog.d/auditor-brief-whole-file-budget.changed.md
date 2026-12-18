* The auditor brief renderer takes `whole_files`, the number of whole files a scope names. For a
  whole-file scope it shows every matching bug, with a character budget of 4000 per scoped file,
  where a fixed cap of five bugs had dropped the rest without a word. Lessons keep their cap of
  three, and the hook and a diff scope (`whole_files` 0) are unchanged.
