* `RECALL_RETRIEVAL_PLANS_JSON` is now checked strictly at startup, so a configuration that used
  to load may stop the server with `RetrievalPlanConfigurationError`. Refused now: an unknown or
  misspelled key (at the top level or in a route), a duplicated key, an empty `scopes`,
  `modalities`, `source_prefixes` or `query_any` list, a route id of `single-tenant-compat-v1` or
  `data-gated-tenant-v1`, a `primary_tenant` missing from `allowed_tenants`, and a `rescue_tenant`
  equal to `primary_tenant`. Each of these used to start cleanly and then route wrongly or fail
  on every request that selected the route. An object or list inside `allowed_tenants` is refused
  with the same error instead of a bare `TypeError`. A `query_any` token with repeated inner
  spaces now matches the query as written, and tokens that are equal once case and inner spaces
  are normalised count as one query signal when routes are ranked.
* A route with no `scopes`, `modalities`, `source_prefixes` or `query_any` no longer matches
  every request. It is used only as `default_route` or when a request names its id, so a
  configuration that relied on such a route as an unnamed catch-all should name it as
  `default_route`.
