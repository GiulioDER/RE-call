* **The `secret` redaction rule reads a label through its Markdown or HTML marks.** In
  `**Password:** x` the rule took the closing `**` for the value: the stored text said
  `[REDACTED:secret]` and still held `x`, for readers and for a hosted embedder. Bold, italic, code
  and strikethrough marks, and `<b>`, `<strong>`, `<i>`, `<em>`, `<u>` and `<code>`, that open and
  close around a credential name or `Authorization` on one line are no longer read as its value. A
  code label followed by prose (`` `API_KEY`: without it ``) now loses the word after it, as
  `API_KEY: without it` already did. A paragraph below a marked credential name is read as prose
  unless it opens with a quoted value or a token shaped one (8 characters or more with a digit or
  `=`, or 24 or more). The rule does not recognize every case. A policy that names several redactions
  now hides the same text whatever order it names them in: everything that applying them one after
  another would hide in any order. Before, one rule could cut a value that another rule needed whole.
  Where two of them hide overlapping text, the marker names the first of `secret`, `email` and
  `phone`. A policy that names both `secret` and `email` therefore hides the host in
  `postgresql://user:password@db.example.com/x` whatever the order; before, it kept the host when it
  named `secret` first. The redaction rules version is now 4, so the next index run redacts again the
  files a policy governs. A value sent to a hosted provider before this release should be rotated.
