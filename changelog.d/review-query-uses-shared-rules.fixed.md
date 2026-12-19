* Review mode of the decision ledger now applies the source policy's `email` and `phone` rules and
  the hosted upload screen's token rules beside its own patterns, and hides what any of them reads.
  A 16 digit card number, plain or separated by blanks or dashes, is redacted whole, and a Google
  API key, a Stripe secret key or an npm token on its own is withheld. Nothing review mode hid
  before is kept now.
