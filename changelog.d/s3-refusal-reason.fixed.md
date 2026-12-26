* A generation built from S3 now says why a document was refused, for example "HTML did not contain
  extractable text or tables". It named the object but gave only the error type,
  `DocumentExtractionError`, while a build from local files gave the reason but not the file. Both
  now give both. From Python, `ExtractingS3ObjectReader` raises `DocumentExtractionError` for a
  refused document, as the local reader does, instead of `ManifestVerificationError`.
