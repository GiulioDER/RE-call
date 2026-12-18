* When `recall index` upgrades a PostgreSQL store from versions 0.15.0 to 0.18.0, it reads
  unchanged memos again if the old parser dropped one of their `supersedes` references. That
  includes `[a/notes.md, b/notes.md]` and `[a/notes.markdown.md, b/notes.markdown]`. The repaired
  references take effect as soon as the index is updated. A store already updated with the
  earlier basename check may read some unaffected memos again once as their fingerprints
  return to normal. Lite refresh already reindexes every memo on its first run after upgrade.
