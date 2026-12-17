* A probe no longer records a wrong value from output in a common Windows encoding. A leading UTF-8
  byte order mark is dropped, where `exact` and `regex` used to keep it in the value and
  `json_pointer` refused the file. UTF-16 without a mark is refused when every character is
  ASCII or three ASCII characters other than NUL stand in a row, also after a Windows text stream
  changed its line ends; `number` used to read 5 from 5432. NUL separated output with one character
  fields can have the same bytes, and is then refused too.
