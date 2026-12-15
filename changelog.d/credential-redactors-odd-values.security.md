* The configuration report (`recall_mcp.config_report`, also shown by the dashboard) and the failure
  signatures the Claude Code knowledge hook stores now hide a credential value that starts with `;`
  (`password=;x`, `?token=;x`, `--access-token=;x`) or follows an empty assignment
  (`token=secret=;x`), and the hook also one that starts with `,`. They read where such a value
  starts from the source policy's `secret` rule instead of each ending it at the delimiter. An
  empty field before the next one (`password=;dbname=recall`) stays readable.
* The install report shows a variable whose name ends in `_PASSWD` as set, never by value.
