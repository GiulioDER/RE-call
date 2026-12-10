from types import SimpleNamespace

import pytest

from recall.rerank import CrossEncoderReranker, NoOpReranker, QwenYesNoReranker, Reranker
from recall.types import Chunk, ScoredChunk


def _hit(cid: str, text: str, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=cid, source="f", text=text), score=score)


def test_noop_preserves_order():
    hits = [_hit("a", "alpha"), _hit("b", "beta")]
    assert NoOpReranker().rerank("q", hits) == hits
    assert isinstance(NoOpReranker(), Reranker)


class _WordTokenizer:
    """A Hugging Face tokenizer in miniature: one id per whitespace word, on first sight.

    `padding_side` is where `pad` puts the pad ids; the Qwen tokenizer pads on the left.
    """

    pad_id = 2

    def __init__(self, padding_side: str = "left") -> None:
        self.padding_side = padding_side
        self.words = ["no", "yes", "<pad>"]

    def _ids(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self.words:
                self.words.append(word)
            ids.append(self.words.index(word))
        return ids

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return self._ids(text)

    def __call__(self, texts, *, max_length=None, truncation=False, padding=False, **kwargs):
        rows = [self._ids(text) for text in texts]
        if truncation and max_length is not None:
            rows = [row[:max_length] for row in rows]
        encoded = {"input_ids": rows}
        return self.pad(encoded) if padding else encoded

    def pad(self, encoded, padding=True, return_tensors=None, max_length=None):
        import numpy as np

        rows = encoded["input_ids"]
        width = max(len(row) for row in rows)
        ids, mask = [], []
        for row in rows:
            fill = width - len(row)
            if self.padding_side == "left":
                ids.append([self.pad_id] * fill + row)
                mask.append([0] * fill + [1] * len(row))
            else:
                ids.append(row + [self.pad_id] * fill)
                mask.append([1] * len(row) + [0] * fill)
        return {"input_ids": np.array(ids), "attention_mask": np.array(mask)}

    def convert_tokens_to_ids(self, token):
        return self.words.index(token)


class _WordQwenModel:
    """Says yes (10) to a prompt that mentions generators, a weak yes (1) otherwise.

    A pad position answers 100, so a score read from padding puts that row first.
    """

    def __init__(self, tokenizer: _WordTokenizer) -> None:
        self.tokenizer = tokenizer
        self.calls = 0
        self.rows: list[list[int]] = []

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        import numpy as np

        self.calls += 1
        self.rows.extend(
            [int(i) for i, m in zip(row, mask) if m] for row, mask in zip(input_ids, attention_mask)
        )
        logits = np.zeros((len(input_ids), len(input_ids[0]), 2))
        relevant = self.tokenizer.words.index("generators") if "generators" in self.tokenizer.words else None
        for b, (row, mask) in enumerate(zip(input_ids, attention_mask)):
            yes = 10.0 if relevant in [int(i) for i in row] else 1.0
            for j, m in enumerate(mask):
                logits[b, j, 1] = yes if m else 100.0
        return SimpleNamespace(logits=logits)


def test_qwen_yes_no_reranker_uses_yes_minus_no_score_and_preserves_hits():
    hits = [
        _hit("irrelevant", "the weather in antarctica"),
        _hit("relevant", "python generators explained"),
    ]
    tokenizer = _WordTokenizer()
    model = _WordQwenModel(tokenizer)
    reranked = QwenYesNoReranker(
        tokenizer=tokenizer,
        causal_lm=model,
    ).rerank("how do loops work", hits)

    assert [hit.chunk.id for hit in reranked] == ["relevant", "irrelevant"]
    assert reranked[0] is hits[1]
    assert model.calls == 1


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_qwen_yes_no_reranker_scores_the_last_nonpad_token(padding_side):
    hits = [
        _hit("irrelevant", "weather"),
        _hit("relevant", "python generators explained at some length"),
    ]
    tokenizer = _WordTokenizer(padding_side)
    model = _WordQwenModel(tokenizer)
    reranked = QwenYesNoReranker(
        tokenizer=tokenizer,
        causal_lm=model,
    ).rerank("how do loops work", hits)

    assert [hit.chunk.id for hit in reranked] == ["relevant", "irrelevant"]
    assert model.calls == 1


def test_qwen_yes_no_reranker_cuts_a_long_document_not_the_assistant_suffix():
    """red_proofs.toml#qwen-reranker-truncates-the-suffix"""
    tokenizer = _WordTokenizer()
    model = _WordQwenModel(tokenizer)
    reranker = QwenYesNoReranker(tokenizer=tokenizer, causal_lm=model, max_length=60)
    long_document = " ".join(f"word{i}" for i in range(200))
    reranker.rerank("how do python generators work", [_hit("long", long_document), _hit("short", "tiny")])

    suffix = tokenizer.encode(QwenYesNoReranker._SUFFIX, add_special_tokens=False)
    prefix = tokenizer.encode(QwenYesNoReranker._PREFIX, add_special_tokens=False)
    assert len(model.rows) == 2
    for row in model.rows:
        assert len(row) <= 60
        assert row[: len(prefix)] == prefix
        assert row[-len(suffix) :] == suffix


try:
    import sentence_transformers  # noqa: F401

    _HAS_ST = True
except ImportError:
    _HAS_ST = False


@pytest.mark.skipif(not _HAS_ST, reason="sentence-transformers not installed (recall[rerank])")
def test_cross_encoder_reorders_relevant_first():
    hits = [
        _hit("irrelevant", "the weather in antarctica is cold and windy"),
        _hit("relevant", "python generators and list comprehensions explained"),
    ]
    rr = CrossEncoderReranker()
    assert isinstance(rr, Reranker)
    reranked = rr.rerank("how do python generators work", hits)
    assert reranked[0].chunk.id == "relevant"


@pytest.mark.skipif(not _HAS_ST, reason="sentence-transformers not installed (recall[rerank])")
def test_cross_encoder_preserves_cosine_score_and_indexed_at():
    # the reranker must REORDER only: leaking raw cross-encoder logits into `score` would
    # corrupt the trust layer, which reads that field as a dense cosine
    from datetime import datetime, timezone

    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    hits = [
        ScoredChunk(chunk=Chunk(id="a", source="f", text="the weather in antarctica"),
                    score=0.41, indexed_at=ts),
        ScoredChunk(chunk=Chunk(id="b", source="f", text="python generators explained"),
                    score=0.41, indexed_at=ts),
    ]
    reranked = CrossEncoderReranker().rerank("how do python generators work", hits)
    assert {h.chunk.id for h in reranked} == {"a", "b"}
    for h in reranked:
        assert h.score == 0.41          # dense cosine preserved
        assert h.indexed_at == ts       # provenance preserved
