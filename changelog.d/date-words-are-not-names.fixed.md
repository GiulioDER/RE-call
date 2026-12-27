* **A date word in a question no longer refuses an answer the memory holds.** The unknown-term check
  took any word mixing letters and digits for a name, so "where am I staying on the 5th of January?"
  was refused when no memory contained "5th", even one that gave the date as "January 5". Ordinals,
  decades, clock times such as `10am`, `10a.m.`, `14h` and `14h30`, and timestamps such as
  `2027-01-05T10:00:00.123Z` and the compact `20270105T100000Z` are no longer checked. Names such as
  `QQ01`, the period codes `FY27`, `2027Q1` and `1H27`, and the spellings `14H`, `24h` and `1030am`
  still are.
