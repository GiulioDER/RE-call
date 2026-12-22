* With fact stating on, checking whether a stated fact is still current reads only the content
  hashes of the memos the facts name, by the source index. `recall_current_facts` and
  `recall_apply_fact` read the hash of every source the tenant or served generation holds whenever
  they met a stated fact, and when that read timed out no stated fact was listed.
