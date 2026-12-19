* A probe no longer records a wrong value from output in a common Windows encoding. A leading byte
  order mark is dropped, where `exact` and `regex` used to keep it in the value and `json_pointer`
  refused the file. Output that holds a NUL, as UTF-16 and UTF-32 text does, is refused unless the
  probe's new optional `encoding` setting says how to read it: `utf-8` (the default), `utf-16-le` or
  `nul-separated`. `number` used to read 5 from 5432, and 1 from `10℃`. An unknown `encoding` refuses
  the registry.
