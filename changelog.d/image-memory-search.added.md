* `recall_search` now reaches the isolated `re-call-multimodal` tenant whenever it holds an image,
  without the question having to mention one: on an authenticated server whose caller may
  federate into that tenant, and once its calibration is certified, the tenant joins as a second
  leg fused by reciprocal rank (k = 60), and its hits are served under
  `RECALL_FEDERATION_MODE=active`. A served image hit carries `image`, the reference to its
  original, beside its text, within the 30 MiB response budget. `recall_search` also accepts an
  `image` (a base64 data URL) to search with: the tenants that hold images embed it with the
  query text, and a search with an image that reaches none of them is refused rather than
  answered from the text alone.
