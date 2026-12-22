* On PostgreSQL a forget or a withdrawal now releases its lock before it returns. It only closed the
  connection that held the lock, and the server frees that a few milliseconds later, so a replay
  receipt stored right after a forget could be refused although the forget had ended.
