* **`python scripts/generate_env_docs.py` reads the checkout it is run from.** It imported
  whichever `recall_mcp` was installed, so in a second worktree, with an editable install of the
  first, it wrote the first checkout's settings into `docs/ENVIRONMENT_GENERATED.md` and
  reported nothing.
