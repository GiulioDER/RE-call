* **A date word in a question no longer refuses an answer the memory holds.** The unknown-term check
  took any word mixing letters and digits for a name, so "where am I staying on the 5th of January?"
  was refused when no memory contained "5th", even one that gave the date as "January 5". Ordinals,
  clock times, decades and timestamps written like `2027-01-05T10:00:00Z` are no longer checked.
  The compact form and a fraction finer than hundredths that ends in `Z` still are, and so are
  names such as `QQ01` and period codes such as `FY27`, `2027Q1` and the half-year `1H27`.
