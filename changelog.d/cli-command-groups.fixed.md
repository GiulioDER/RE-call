* The calibration, generation, extraction, and rewrite CLI command families now live in focused
  modules. `recall extract run --recheck` without `--cache` refuses before reading the corpus, and
  dashboard startup reaps the SSH process when its tunnel times out.
