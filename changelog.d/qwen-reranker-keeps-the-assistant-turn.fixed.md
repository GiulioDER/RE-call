* The `coreb-code` reranker (`QwenYesNoReranker`) now cuts a long document to fit its
  `max_length`, never the prompt template. It truncated the whole prompt on the right, so for a
  long document the closing assistant turn was cut and the yes or no score was read from inside
  the document.
