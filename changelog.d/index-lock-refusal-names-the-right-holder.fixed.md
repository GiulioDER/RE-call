* When a second indexer is refused, the message names the run actually holding the lock. It
  could name a backend in another database on the same server that held the same lock key, and
  on a machine with a non-ASCII hostname it lost the pid: PostgreSQL stores each non-ASCII byte
  of `application_name` as a four character `\xNN` escape and then clips it to 63, so the host
  filled the budget. The name is now built and clipped in the form the server stores.
