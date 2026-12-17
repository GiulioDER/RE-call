* The write-time hook shows where a memo's rule applies. When a memo it injects before a write
  states a [scope](docs/API.md#memo-scope), the hook prints it as a `Scope:` line above the memo's
  text. The line is printed whole and does not count toward the limit on the text, so a rule cut
  short still arrives with the limit its author stated. A memo without a scope is printed as before.
