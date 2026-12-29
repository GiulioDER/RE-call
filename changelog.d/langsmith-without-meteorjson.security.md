* `meteorjson` stays out of the uv lock and the audited dependency set, as `orjson` did. langsmith
  asks for this fork since 0.16.11 and works without it. Its only release, 3.13.0, carries
  GHSA-qqhf-38q8-r27p, GHSA-qrww-563p-hxwh and GHSA-42ff-wvjr-wm4m, with no fixed version. A
  `pip install` of the `langchain` or `voyage` extra still pulls it: uninstall it if nothing else
  needs it.
