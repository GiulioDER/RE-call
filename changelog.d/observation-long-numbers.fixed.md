* **A fact with a long number is no longer refuted by the float measured for it.** A `json_pointer`
  probe reads a JSON number with a fraction or an exponent as a float, which drops digits past about
  the seventeenth, so a fact stating `0.123456789012345678901` was refused and listed as refuted by
  an output with that same number. A number, or a text that reads as one, now also equals the float
  it rounds to. A number other than zero never equals `0.0`. A JSON number with neither a
  fraction nor an exponent is read exactly, as before.
