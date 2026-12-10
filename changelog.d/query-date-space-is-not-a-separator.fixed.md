* A query such as "what failed in 2024 3 runs" is now read as the year 2024. A date written with
  a space between year and month (`2024 3`) was taken for March 2024, which hid the year from entity
  and date resolution. Dates separated by `-`, `/` or `.` read as before.
