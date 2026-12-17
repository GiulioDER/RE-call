* A source policy's `email` redaction scans a long run of address characters once. A 20 KB run such
  as `a.a.a.` with no address in it took over two seconds, four times as long for each doubling.
  What the rule redacts is unchanged, so stored text does not need a new index run.
