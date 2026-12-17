* The Lite schema compaction refusal explains that optional vacuuming compacts the file as part of
  an intentional erasure. Lite erasure already zeroes freed bytes. If another reader blocks the
  closing checkpoint, the erasure receipt explains that the write-ahead log may retain bytes until a
  checkpoint can truncate it.
