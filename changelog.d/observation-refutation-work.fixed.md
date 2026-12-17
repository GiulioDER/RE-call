* **Listing current facts no longer slows with facts times observations.** Each listed fact was
  compared with every live observation of the tenant, so 200 facts beside 200 observations took
  about three seconds. A fact is now compared only with the observations of its own key. What is
  listed, and in which order, is unchanged.
