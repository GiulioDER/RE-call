* **A date word in a question no longer refuses an answer the memory holds.** The unknown-term check
  took any word mixing letters and digits for a name, so "where am I staying on the 5th of January?"
  was refused when no memory contained "5th", even one that gave the date as "January 5". Ordinals,
  clock times, decades and pieces of an ISO timestamp are no longer checked. Names such as `QQ01`,
  and period codes such as `FY27` and `2027Q1`, still are.
