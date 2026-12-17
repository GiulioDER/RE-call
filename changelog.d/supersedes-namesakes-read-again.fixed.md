* A memo whose `supersedes` names two files of the same name in different folders, such as
  `[a/notes.md, b/notes.md]`, now retires both in a PostgreSQL store filled with `recall index`.
  Versions 0.15.0 to 0.18.0 stored only the first reference. The reading was fixed, but an
  unchanged memo was skipped, so the second file was still served as current. The next
  `recall index` indexes each such memo once more, embedding its text again where the cache does
  not hold it, and no other file is indexed again for this. A Lite store needs no separate repair:
  its first refresh after the upgrade already indexes every memo again.
