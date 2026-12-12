* `recall index <file> --project P` now refuses a single file. Its stored name was the bare
  basename, and within a declared project that name is the file's identity, so indexing
  `/b/notes.md` deleted every row of `/a/notes.md` (or of the project's own `notes.md`), or was
  skipped as already indexed when the contents matched. Index the folder that holds the file,
  with `--glob` to narrow it, or omit `--project`.
