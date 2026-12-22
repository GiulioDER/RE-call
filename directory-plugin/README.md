# RE-call Notes

Two skills that help Claude use and maintain the Markdown notes in your project: the decisions,
failures and constraints that the code does not show. Claude checks them before a risky step, and
writes a new one when you ask.

The plugin is complete as installed. It works with the files already in your repository and needs
no account, no key and no other software.

## Skills

| Skill | What it does |
|---|---|
| `check-project-notes` | Searches the project's notes and decision records, checks whether a match is still current, and reports it with file and line |
| `write-project-note` | Drafts one note with its reason and scope, shows it to you, and saves it once you agree; also corrects or retires a note that is wrong |

Claude uses them when your request matches. You can also call them directly, as
`/recall-rag-notes:check-project-notes` and `/recall-rag-notes:write-project-note`.

## Examples

1. **Ask what was decided.** "Did we already decide against Redis for the job queue?" Claude
   searches the notes, opens the matching decision record, and answers with the file, the line and
   the reason, or says that it found nothing and where it looked.
2. **Check before a risky step.** "Run the orders migration, but check our notes first." Claude
   looks for earlier trouble with migrations and that table, and tells you what it found before
   running anything.
3. **Record a failure.** "Write a note: the release failed because the changelog date was in local
   time, not UTC." Claude drafts a note with the fact, the cause and what to do, and saves it to
   `notes/` once you agree.
4. **Replace a wrong note.** "The note about the 30 second timeout is out of date, it is 60 now."
   Claude marks the old note as superseded, points it to the new one, and shows you both changes.

## What it reads, writes and sends

- **Reads:** files inside the open project: its Markdown notes, and the code, tests and commit
  history when Claude checks a note against them. The skills tell Claude not to read its own
  memory, your transcripts or files outside the project.
- **Writes:** one note at a time inside the project, after showing you the text and the path.
- **Sends:** the plugin contains only skill text. It has no hooks, scripts or connectors, makes no
  network requests and collects no data. Claude processes the notes it opens as it does any other
  file in your project.

## Troubleshooting

- **Claude finds no notes.** Name the folder in your request, or mention it in `CLAUDE.md` or
  `README.md`, for example "Decision records are in `docs/decisions/`".
- **A skill does not start.** Call it by name with the commands above.
- **Claude relies on an outdated note.** Say so, and ask it to supersede or retire the note.

Questions and problems: [open an issue](https://github.com/GiulioDER/RE-call/issues). The plugin is
maintained in the [RE-call repository](https://github.com/GiulioDER/RE-call/tree/master/directory-plugin).

License: AGPL-3.0-only.
