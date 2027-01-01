# Relative dates

Works out the real dates behind words such as "yesterday" from the day a memo says it was written or spoken, and returns them beside the text of a search hit.

## Reach it

Set `RECALL_RELATIVE_DATES=1` and state `said_at` in a memo's front matter; `recall search`, `recall_search`, `recall_evidence` and `recall_related` then return `dates`. See [Relative dates](../API.md#relative-dates).

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_relative_dates.py tests/test_relative_dates_served.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- A hit with no `dates` is the normal answer for a memo without `said_at`, for a phrase people read two ways, for a sentence with another sign of time in it, for text under a title or a list line that names another day, and for a paragraph with quoted words or code. It is not a fault.
- State `said_at` only on memos in which people talk about their own days. On general chat with pasted text most of the dates shown are wrong (see the warning at the start of that section of the API).
- A memo indexed before RE-call knew `said_at` shows no dates until it changes and is indexed again.
- The PostgreSQL cases skip unless `RECALL_TEST_DSN` names this checkout's own database. A run with skips proves the Lite store only.
- The block proves the rule and where the dates are served. How often the dates are right on natural text is a separate measurement.
