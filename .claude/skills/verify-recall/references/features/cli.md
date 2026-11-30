# The `recall` command line

The `recall` command tree, its global options and the helpers its command families share.

## Reach it

Run `recall --help`; every command lists itself there.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli --help >/dev/null
python -m pytest -q tests/test_every_command_classifies_table.py tests/test_cli_trust_mode.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- `tests/test_every_command_classifies_table.py` fails on a new command until it is classified for `--table`.
