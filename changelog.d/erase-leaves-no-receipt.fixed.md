* An erasure no longer leaves a replay receipt that names an erased fact. `recall_apply_fact` wrote
  its receipt after committing the fact, so a forget or a tenant erase in between missed it, and the
  receipt kept ids that hash the erased value. It now stores the receipt only while those ids are
  still held and, on PostgreSQL, no erasure is running; otherwise the caller gets its answer and can
  send the same `request_id` again. A refusal the fact ledger did not record (`REQUEST_ID_REUSED`,
  `REQUEST_ID_RESERVED`) keeps no receipt either: a retry is judged again.
* `recall provenance erase --yes` deletes the tenant's replay receipts also when there is no fact
  value left to erase, and in a lite file that holds receipts and no fact table. Before, it reported
  success and left them. On PostgreSQL every tenant erase now appends its row to
  `recall_fact_redactions`. The preview no longer prints `receipts_deleted: 0`, which it never counted.
