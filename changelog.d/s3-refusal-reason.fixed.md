* The S3 reader now includes the object URI and refusal reason in its exception. For example, an
  empty HTML document gives the reason "HTML did not contain extractable text or tables". The local
  reader includes the file name and refusal reason. Python callers that caught
  `ManifestVerificationError` for a refused S3 document should now catch `DocumentExtractionError`
  from `ExtractingS3ObjectReader`. When a parser rejects an EPUB, the reason is now the type of the
  error, for example `BadZipFile`, without the parser's own text.
