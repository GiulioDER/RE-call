* A command probe now holds its 10 second limit when the command leaves another process holding
  its output: the command and what it started are killed when the probe ends. Its output is read
  only up to the 64 KB cap, so a command that writes without end no longer fills the server's
  memory before it is refused.
