* The directory `recall observe` or the server is started in no longer chooses what a probe
  measures. A file probe must name an absolute `path`: a registry that holds a relative one is now
  refused as a whole, as for any malformed entry. A command probe runs in the root directory of its
  executable's path, so a command that relied on the working directory must name absolute paths in
  its arguments, for example `git -C /srv/app rev-parse HEAD`.
