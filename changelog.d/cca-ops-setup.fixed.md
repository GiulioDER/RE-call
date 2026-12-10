* Bind restore validation to the restored writer and check the configured checksum format before
  provisioning a drill. Use the same source name for drill targets and their IAM resource patterns.
* Verify secret rotation against explicit version expectations and label tasks with the versions
  loaded at bootstrap. Preserve SDK binary secret values and reject ambiguous destination mappings.
* Make setup preserve literal dotenv values, conceal interactive credentials, pin the selected
  reranker, and validate calibration labels and the database used for schema preparation.
* Make semantic lint ignore directory matches and ambiguous reference stems while allowing enough
  retrieval candidates for long memos.
