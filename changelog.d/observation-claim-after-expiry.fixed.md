* **A fact claimed again after the observation that refuted it expired is current again.** The claim
  was accepted as a `DUPLICATE` and the fact stayed under `refuted`, because it was judged by the time
  of its first assertion. A fact is now judged by its latest assertion whose memo is still served, in
  `recall_current_facts` and in the check that decides whether a new value needs a supersession link.
  Judging many facts against many observations of one key is also faster.
