* The credential token rules of the hosted upload screen moved out of `recall_hooks.screening` into
  a new package, `recall_rules`, that imports only the standard library and ships in the wheel and
  the sdist. The screen finds the same tokens as before, and now reads a long run of signed token
  prefixes in linear time. `recall_hooks` needs an install that includes `recall_rules`.
