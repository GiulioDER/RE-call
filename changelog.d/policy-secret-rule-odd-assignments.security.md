* A source policy's `secret` redaction now hides three credential assignments it used to store as
  written: `passwd=...` (`DB_PASSWD` and other prefixed names included), a value that starts with
  `,` or `;` (`password=,x`, `token=;x`), and a value that is itself an empty assignment
  (`token=secret=`). An empty field before the next one (`Password=;Server=db`), a comment after an
  empty setting, and the paths `/etc/passwd:` and `/usr/bin/passwd:` stay readable. Query review
  mode now relies on this rule alone, without a pattern of its own for these shapes. The redaction
  rules version is now 3, so the next index run re-indexes every file under a source policy once and
  redacts again what it stored; served chunks keep their old text until then.
