* A frontmatter `title:` written as a YAML block scalar (`title: >` or `title: |`) is now read
  from its indented lines, with its quotes kept as written, and an empty `title:` falls back to
  the first H1 and then the file name. The block indicator (a lone `>` or `|`) or an empty
  string used to become the title.
