* A fact probe refuses, as a probe error, output that JSON parsing cannot read (an integer of more
  than 4,300 digits, very deep nesting), and a value or a registry entry that holds a NUL character,
  which PostgreSQL cannot store. A pointer token such as `²` names nothing; it raised an error.
* A probe registry refuses a `ttl_seconds` above 1,000 years. Such a probe was accepted and then
  failed on every measurement.
