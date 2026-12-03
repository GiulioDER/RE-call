# Authentication, tenancy and source policy

Bearer tokens and OIDC for the HTTP transport, tenant mapping and source policy.

## Reach it

A client sends a bearer token to the MCP server's HTTP transport; see `docs/AUTH.md`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_auth*.py tests/test_oidc*.py tests/test_security*.py tests/test_secret_redactors.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Nothing recorded yet. Add what broke, and what looks broken but is not, when you find it.
