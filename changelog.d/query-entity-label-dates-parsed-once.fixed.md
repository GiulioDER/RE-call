* Query entity resolution parses each dated graph label once per loaded graph instead of once per
  search whose query holds a date, and the parser and the label prefilter read one list of date
  forms, so a form added to one can no longer silently stop dated labels resolving. Which entities a
  query resolves to is unchanged.
