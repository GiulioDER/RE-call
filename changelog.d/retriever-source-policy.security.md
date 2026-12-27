* **The LangChain and LlamaIndex retrievers can apply a source policy.** `RecallRetriever.from_store`
  offered no way to pass one, so an application whose corpus has a policy got documents, nodes and
  evidence from sources that policy denies. Both now take `security_policy` and `access_context`, and
  leave out what the policy denies to that caller. **An application that relies on
  `RECALL_SOURCE_POLICY_FILE` must pass them:** the retrievers still do not read that variable, because
  one process may serve several people, and without the arguments they search every source as before.
  **Index the corpus again under the policy first:** once it is passed, content that was not indexed
  under that exact policy is not found.
  See [the guide](docs/GETTING_STARTED.md#source-policy-in-a-retriever).
