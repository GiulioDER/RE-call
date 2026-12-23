* The prompt hook finds memos in subfolders. It listed only the top level of the memory folder, while
  the index reads every level, so a memo `recall_remember` saved in a subfolder such as `handoffs/`
  was never offered and nothing said so.
* The prompt hook marks a record that a later one replaces. It ignored `supersedes:`, so the old
  record could be listed first, as if it were current. It now comes last, with the path of the record that
  replaced it, by the same rules as `recall_search`. If the check cannot run, the hook says so.
