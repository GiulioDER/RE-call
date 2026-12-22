* **The Claude directory plugin is now RE-call Notes (`recall-rag-notes`), and installs nothing.**
  The directory refused RE-call Setup because its text told Claude to install a local MCP server
  that the plugin does not declare, which only Verified organizations may ship. The plugin now holds
  two skills that work on a project's own Markdown notes: `check-project-notes` and
  `write-project-note`. To install RE-call itself, follow [the Lite guide](docs/LITE.md).
