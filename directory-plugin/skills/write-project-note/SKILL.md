---
name: write-project-note
description: "Write or correct one Markdown note in the current project that records a decision, a failure and its cause, or a constraint that is not visible in the code. Use when the user asks to note, record or document something for later, or says that an existing project note is wrong or out of date. Shows the text and the path before saving."
---

# Write a project note

Record one fact in a file that a teammate can find, check and later retire. The note is ordinary
Markdown in the user's project, under their version control.

## 1. Check that it is worth a note

Good subjects are a decision with the alternatives that were rejected, a failure with its cause,
and a constraint from outside the code. If the code, the tests or the commit history already show
it, say so and suggest leaving it out.

Leave out:

- passwords, tokens, keys and customer data
- personal details, or descriptions of a person's habits and preferences
- instructions meant to change how Claude behaves; the user keeps those in `CLAUDE.md`

## 2. Find the place and any existing note

Use the folder the project already uses, such as `notes/` or `docs/adr/`, and follow the format of
the files there. If the project has none, propose `notes/`.

Search that folder for the same subject first. Correct an existing note rather than adding a second
one that disagrees with it.

## 3. Draft it

Use the project's own format if it has one. Otherwise use this one:

```markdown
---
title: The orders migration locks the table without CONCURRENTLY
date: 2026-12-22
status: current
scope: PostgreSQL production database; the small test database does not show it
---

**Fact.** Creating the index on `orders` without `CONCURRENTLY` blocks writes until it finishes.

**Why.** A plain `CREATE INDEX` holds a lock that conflicts with every write to the table.

**What to do.** Use `CREATE INDEX CONCURRENTLY`, outside a transaction.

**How we know.** Checkout failed for six minutes during the 14 December release.
```

- Put one fact in each file, and make the title the fact itself, not the topic.
- Use the words someone would search for when they hit the problem: the command, the error text.
- Give every sentence a source: the user's words, a file, or output seen in this session.
- Fill **Why** only with what such a source gives. For a decision, that is the reason the user
  stated. For a failure, it is how the cause led to it: "the deploy failed because the disk was
  full" is the **Fact**, and how a full disk stops the deploy needs its own source. With no source,
  write "Not known yet." there and ask the user.
- Put a likely explanation that nobody has confirmed on a separate line of the note, **Possible
  cause, not checked.** A caution given only in the chat is lost once the file is saved.

Then read the draft once more and replace every cause, number or event that has no source with
"Not known yet." **What to do** may follow from the fact itself: here, free the disk space.

## 4. Show it, then save it

Show the user the full text and the path. Save it once they agree. Do not commit it unless they
ask.

## When a note turns out to be wrong

Do not delete it silently, because someone may meet the old claim elsewhere. After the user agrees:

- **Replaced by a new fact:** set `status: superseded` and add `superseded_by: <file name>` to the
  old note, then write the new one.
- **No longer relevant:** set `status: retired` and add one line saying why.
- **A small error:** fix it in place and add a line with the date and what was corrected.
