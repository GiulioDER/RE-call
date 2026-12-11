* orjson is no longer installed with RE-call. It came in only through langsmith (with the
  `langchain` extra), which works without it, and every orjson release up to 3.13.0 carries
  PYSEC-2026-4403, PYSEC-2026-4405 and PYSEC-2026-4406. A `pip install "recall-rag[langchain]"`
  still pulls it, because langsmith declares it; the uv lock and the audited dependency set do not.
