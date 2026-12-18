* The `number` parser of a probe refuses a number of more than 4300 digits before the decimal
  point; digits after the point are not limited by this. Output as short as
  `1e200000` used to be written out as an integer, which held the server for seconds and four times
  longer for every doubling of the exponent.
