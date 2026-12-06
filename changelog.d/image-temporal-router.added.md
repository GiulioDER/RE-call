* A question that asks when something happened is no longer sent to the image tenant
  (`re-call-multimodal`): an image does not record when it was taken, and these questions scored
  below chance there. `recall_search` answers them from the text tenants; a search of the image
  tenant itself returns `decision_state: out_of_scope` with no hits, which is neither an empty
  memory nor a trust refusal, and `recall search` exits with the new status 6. A search that sends
  an image is not set aside. See [the multimodal guide](docs/MULTIMODAL.md#temporal-questions).
