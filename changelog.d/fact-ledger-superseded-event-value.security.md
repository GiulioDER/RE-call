* Erasing facts (`recall provenance erase`, `recall_forget`, `recall_withdraw`) now also erases a
  value held by a `superseded` event. `recall provenance apply --sqlite-path` used to write the new
  value into that event as well, and an erase reported success while the event kept it in plain
  text. New events hold no value, as on the other ledgers. In a lite store, a value an
  earlier erase left behind goes with the next erase of facts in that store. Run
  `recall provenance erase --yes` again only for a tenant you already erased as a whole: it
  irreversibly erases every fact value of the tenant. No command erases a standalone
  `--sqlite-path` file that is not a lite store: to remove a value from one, delete the file yourself.
