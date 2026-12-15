* **Current facts no longer list a restated fact whose memo is not served.** When a fact had been
  superseded and then stated again from another memo, a read from the current-facts tables also
  counted the memo of the retired statement, so the fact stayed listed after the store stopped
  serving the memo that states it now. The read now gives the same answer as replaying the ledger.
