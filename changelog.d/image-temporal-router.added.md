* Automatic federation in `recall_search` omits the image tenant (`re-call-multimodal`) for text
  questions that ask when something happened. A direct image tenant search returns
  `decision_state: out_of_scope` with no hits. The CLI labels it `OUT OF SCOPE` and exits with status 6.
  The decision ledger and dashboard track this outcome separately. A search that sends an image remains eligible. See [the multimodal guide](docs/MULTIMODAL.md#temporal-questions).
