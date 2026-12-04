# Changelog fragments

Each change that a user would notice adds one file here instead of editing `CHANGELOG.md`. Two
pull requests then add two files, where entries written under `## [Unreleased]` made them edit the
same lines and conflict. `python scripts/release.py X.Y.Z --apply` builds the release's section in
`CHANGELOG.md` from these files and deletes them. It refuses while anything here is not committed,
so git can restore every file it deletes.

## Name

`<kebab-name>.<section>.md`, where the name says what changed and the section is one of:

| suffix | heading in the release |
|---|---|
| `upgrade` | Upgrade notes |
| `added` | Added |
| `changed` | Changed |
| `removed` | Removed |
| `fixed` | Fixed |
| `security` | Security |
| `evaluation` | Evaluation and limits |

For example `forget-preview-counts.fixed.md`. Within a section, entries are listed in file name
order.

## Content

One or more bullets starting with `* `, wrapped at 100 columns, saying what changed for a user and
why, as the entries in `CHANGELOG.md` do. No heading: the file name gives the section. Write links
as they will read from `CHANGELOG.md` at the repository root, for example `[the guide](docs/LITE.md)`.
A change that breaks schema or API says `BREAKING`; the release script then refuses a patch bump.

`python scripts/check_docs.py` refuses a misnamed file here, one that does not start with `* ` or
holds a heading, a broken link in one, and any entry written under `## [Unreleased]` in
`CHANGELOG.md`. The wrapping, the wording and the `BREAKING` marker are for review to check.
