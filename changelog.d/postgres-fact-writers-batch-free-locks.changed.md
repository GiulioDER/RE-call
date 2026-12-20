* PostgreSQL fact erasure and other fact writers acquire free conflict keys in batches ordered by
  key. A contested key still waits under the existing lock limits before any later key is attempted.
