# Strict trust mode is the default, and it refuses before retrieval

Without a **Certified** **Calibration** bound to the active **Generation**, a search is a
**Refusal** with a **Failure code**, raised before retrieval runs so it can carry no corpus text.
Retrieving anyway is the opt-in **Development mode**, which marks every result **Degraded** in
band. The reasoning and the code list are in the module docstring of `recall/trust_policy.py`.

## Considered Options

- **A fallback threshold when no calibration applies.** This was the earlier behaviour: an
  uncertified 0.50 floor stamped normal looking **Verdicts** on every **Hit**, and nothing in the
  result said the number behind them was invented. Dropped for that reason.
- **Degrade by default and warn.** Rejected: integrations rebuild results from their parts, and a
  warning that one of them drops turns an untrusted answer into one that looks trusted.

## Consequences

Callers automate on the **Failure codes**, so renaming one is a breaking change;
`tests/test_trust_policy.py` pins their spelling.
