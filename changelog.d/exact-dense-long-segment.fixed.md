* An exact dense search no longer fails outright when one chunk in scope carries an all-digit
  `segment` of 20 or more digits (for example from document frontmatter). Its tie-break cast that
  value to `bigint`, which raised "out of range" for the whole query; it now ranks the segment as
  a number, through the same cast the chunk ordinal tie-break uses.
