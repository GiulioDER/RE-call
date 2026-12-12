from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from typing import Any, cast

from recall.rerank_base import (
    COREB_CODE_RERANKER_MODEL,
    COREB_CODE_RERANKER_REVISION,
    _refuse_shadowing_path,
    _set_inference_threads,
)
from recall.types import ScoredChunk


class QwenYesNoReranker:
    """Reorder hits with a Qwen-style yes/no causal-LM reranker.

    CoREB's code reranker is fine-tuned from Qwen3-Reranker-4B and is not a
    `sentence-transformers.CrossEncoder`. Its published score is the logit difference between the
    next-token "yes" and "no" answers, so it needs a dedicated loader instead of the cross-encoder
    path above.
    """

    _PREFIX = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and the Instruct "
        'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
    )
    _SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
    _INSTRUCT = "Given a code search query, does the following code snippet match the query intent?"

    def __init__(
        self,
        model: str = COREB_CODE_RERANKER_MODEL,
        revision: str | None = COREB_CODE_RERANKER_REVISION,
        *,
        max_length: int = 8192,
        batch_size: int = 4,
        inference_threads: int | None = None,
        trust_remote_code: bool = False,
        tokenizer: object | None = None,
        causal_lm: object | None = None,
    ) -> None:
        _set_inference_threads(inference_threads)
        if tokenizer is None or causal_lm is None:
            if model == COREB_CODE_RERANKER_MODEL:
                _refuse_shadowing_path(model, "coreb-code")
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover  # transformers is an optional dependency
                raise ImportError(
                    'QwenYesNoReranker requires: pip install "recall-rag[rerank]"'
                ) from exc
            tokenizer = AutoTokenizer.from_pretrained(
                model, revision=revision, trust_remote_code=trust_remote_code
            )
            causal_lm = AutoModelForCausalLM.from_pretrained(
                model,
                revision=revision,
                trust_remote_code=trust_remote_code,
                torch_dtype="auto",
            )
        self._tokenizer: Any = tokenizer
        self._model: Any = causal_lm
        self._max_length = max_length
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._batch_size = batch_size
        eval_method = getattr(self._model, "eval", None)
        if callable(eval_method):
            eval_method()
        tokenizer_for_ids = cast(Any, self._tokenizer)
        self._yes_id = tokenizer_for_ids.convert_tokens_to_ids("yes")
        self._no_id = tokenizer_for_ids.convert_tokens_to_ids("no")
        if self._yes_id is None or self._no_id is None:
            raise ValueError("reranker tokenizer must expose yes/no token ids")

    def _pair(self, query: str, document: str) -> str:
        return f"<Instruct>: {self._INSTRUCT}\n<Query>: {query}\n<Document>: {document}"

    def _encode(self, query: str, documents: list[str]) -> Any:
        """Token ids for each prompt, the query and document cut to fit, never the template.

        The chat prefix and the assistant suffix are encoded apart and joined around each pair
        after the pair is truncated, so a long document loses its tail and the score is still
        read after the assistant turn opens. Truncating the joined prompt cut the suffix first.
        """
        prefix_ids = self._tokenizer.encode(self._PREFIX, add_special_tokens=False)
        suffix_ids = self._tokenizer.encode(self._SUFFIX, add_special_tokens=False)
        budget = self._max_length - len(prefix_ids) - len(suffix_ids)
        if budget < 1:
            raise ValueError("max_length leaves no room for the query and document")
        pairs = self._tokenizer(
            [self._pair(query, document) for document in documents],
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=budget,
            add_special_tokens=False,
        )
        pairs["input_ids"] = [prefix_ids + list(ids) + suffix_ids for ids in pairs["input_ids"]]
        return self._tokenizer.pad(
            pairs, padding=True, return_tensors="pt", max_length=self._max_length
        )

    def _device(self) -> object | None:
        device = getattr(self._model, "device", None)
        if device is not None:
            return cast(object, device)
        parameters = getattr(self._model, "parameters", None)
        if callable(parameters):
            try:
                return cast(object, next(parameters()).device)
            except (StopIteration, AttributeError, TypeError):
                return None
        return None

    def _score_batch(self, query: str, documents: list[str]) -> list[float]:
        inputs = self._encode(query, documents)
        device = self._device()
        if device is not None:
            move = getattr(inputs, "to", None)
            if callable(move):
                inputs = move(device)
            else:
                inputs = {
                    key: value.to(device) if hasattr(value, "to") else value
                    for key, value in inputs.items()
                }
        try:
            import torch

            guard = torch.inference_mode()
        except ImportError:  # pragma: no cover - used by fake-model unit tests
            guard = nullcontext()
        with guard:
            outputs = self._model(**inputs)
        logits = outputs.logits
        attention_mask = inputs.get("attention_mask") if hasattr(inputs, "get") else None
        if attention_mask is None:
            scores = logits[:, -1, self._yes_id] - logits[:, -1, self._no_id]
        else:
            positions = self._last_nonpad_positions(attention_mask)
            scores = [
                logits[row, position, self._yes_id] - logits[row, position, self._no_id]
                for row, position in enumerate(positions)
            ]
        detach = getattr(scores, "detach", None)
        if callable(detach):
            scores = detach()
        cpu = getattr(scores, "cpu", None)
        if callable(cpu):
            scores = cpu()
        values = scores.tolist() if hasattr(scores, "tolist") else list(scores)
        return [float(value) for value in values]

    def _last_nonpad_positions(self, attention_mask: object) -> list[int]:
        tolist = getattr(attention_mask, "tolist", None)
        rows = cast(
            "Iterable[Iterable[object]]", tolist() if callable(tolist) else attention_mask
        )
        positions: list[int] = []
        for row in rows:
            last: int | None = None
            for index, value in enumerate(row):
                if bool(value):
                    last = index
            if last is None:
                raise ValueError("reranker tokenizer returned an empty attention row")
            positions.append(last)
        return positions

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        if not hits:
            return hits
        scores: list[float] = []
        for i in range(0, len(hits), self._batch_size):
            batch = [hit.chunk.text for hit in hits[i : i + self._batch_size]]
            scores.extend(self._score_batch(query, batch))
        order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
        return [hits[i] for i in order]
