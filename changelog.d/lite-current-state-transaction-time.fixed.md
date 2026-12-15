* A transaction time replay (`known_as_of`) of the current state projection on the lite edition
  now dates each record by its chunks' `first_indexed_at`, the instant the supersession edges are
  already dated by. Before, every lite chunk was read as undated, so a document indexed after
  `known_as_of` was reported `current` rather than `not_yet_known`, and a dependent of it stayed
  current under dependency enforcement. A store that cannot date its chunks now refuses a
  `known_as_of` projection instead of answering it as if every chunk were known; the trust gate
  turns that refusal into `DEPENDENCY_UNAVAILABLE`.
