* Keep late federation work from overriding the primary deadline decision.
* Count trusted graph additions in the final query construction response.
* Report the actual corpus generation in Lite reasoning graph projections.
* Keep undefined graph cosine scores from displacing finite evidence.
* Reuse the matching retrieval vector when scoring query construction graph candidates.
* Return a structured refusal when the fact probe registry has invalid field types or encoding.
* Skip graph candidate metadata reads when no evidence slot can be filled.
* Make MCP fact workers use the server settings and validate the PostgreSQL controller target.
* Keep trusted graph additions bound to the seed retrieval's calibration.
* Return a stable MCP error when a registered probe cannot be measured.
* Reserve fact probe cooldowns before capture so concurrent requests and failed measurements
  respect the same one-minute interval.
