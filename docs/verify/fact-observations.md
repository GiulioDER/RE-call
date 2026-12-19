# Fact observations and probes

A typed fact is checked against a value a probe measured: the server runs a probe the operator
registered, parses its output with a fixed parser, and records a captured observation. A fact
that contradicts a live observation is refuted, and a claim that contradicts one
before it expires is refused.

**Sub-features:**

- `observe`: `recall_observe_fact(probe=...)` records an observation and lists the key's facts
  under `fits` and `refuted`.
- `serve-refuted`: `recall_current_facts` lists a refuted fact under `refuted`, beside the
  observation that refuted it, and every listed fact with its key's latest observations.
- `gate`: `recall_apply_fact` refuses a claim that contradicts a live, unexpired
  observation, `CONTRADICTS_OBSERVATION`, and records nothing.
- `successor`: the measured value is applied with no supersession link.
- `remove`: `recall observations remove <id>` takes an observation back and restores what it
  refuted.
- `erase`: `recall provenance erase --yes` takes the value and the output hash out of every
  observation that measured a value it erases, and reports `observations_redacted`. What such an
  observation refuted is still refused.
- `local`: `recall observe <id>` runs a probe of `~/.recall/probes.toml` on the workstation and
  prints a signed observation; `recall_observe_fact(signed=...)` records it as `captured-local`
  once the signature verifies, and refuses an edited, stale, replayed or other-tenant text.

## Reach it

Register a probe in the TOML file `RECALL_PROBE_REGISTRY` names on the serving host, then call
`recall_observe_fact` with its id over MCP. For a command that runs on the workstation, register
it in `~/.recall/probes.toml` beside a key in `~/.recall/probe.key`, give the server a copy of the
key in `RECALL_LOCAL_PROBE_KEY_FILE`, run `recall observe <id>`, and pass its `signed` text to
`recall_observe_fact`. List or remove observations with
`recall observations list` and `recall observations remove <id>`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli observations --help >/dev/null
python -m recall.cli observe --help >/dev/null
python -m pytest -q tests/test_fact_observations.py tests/test_fact_probes.py tests/test_fact_observations_lite_mcp.py tests/test_lite_cli_observations.py tests/test_fact_observation_erasure.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- Only a single-valued predicate can be probed; the registry refuses a probe of a set or event
  predicate, since one observed email does not refute another.
- The server reserves each probe attempt for one minute. Concurrent calls and retries after a
  failed measurement receive a cooldown refusal during that minute.
- An expired observation keeps what it refuted, but judges no claim recorded after it expired.
- After an erase, an erased observation refuses every claim of its key that holds at the
  instant it was observed, the true value included, until it expires or is removed.
- A signed observation is accepted within five minutes of its measurement and only once; run
  `recall observe` again rather than resending old text.
- `tests/test_fact_observations_postgres.py`, and the `pg` cases of
  `tests/test_fact_observation_erasure.py`, need the checkout's own database (`CLAUDE.md`).
