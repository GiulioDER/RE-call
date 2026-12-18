* Withdrawing a memo now gives back what its fact replaced in two cases where it did not. When two
  memos stated one fact and each was withdrawn in a call of its own, the value the fact had
  replaced stayed retired, although one call for both gave it back. When a memo stated a value
  again after another value had replaced it, the older replaced memo counted as still stating the
  value, so the withdrawal changed nothing. One case remains: when the memo withdrawn first is the
  only one that recorded the replacement and another memo still states the fact, the replaced value
  can stay retired. Naming every memo that states the fact in one call undoes the replacement, as
  does withdrawing the first again after the others. `facts_withdrawn` counts the facts taken back
  that no remaining memo lists for any date.
