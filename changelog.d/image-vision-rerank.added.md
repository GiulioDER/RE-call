* Add an opt-in vision re-rank for image memories: with `RECALL_VISION_RERANK` naming a hosted
  vision model, searches of the image tenant show the top 20 images to that model and serve its
  ranking first, without changing scores or the trust verdict. It sends the query and images to
  OpenRouter, so it is off by default ([the multimodal guide](docs/MULTIMODAL.md#searching-image-memories)).
