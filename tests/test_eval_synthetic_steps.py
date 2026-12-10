"""Characterization of `recall.eval.synthetic.generate`: the corpus each step writes, byte for byte.

The generator draws every value from one seeded `random.Random`, so the order in which its steps
consume it is part of the published corpus: answerable facts, then unanswerable queries (which
draw nothing), then supersession pairs, expired facts and filler. The expected digest and values
were taken from `generate` before it was split into its steps, so the split is held to the same
files, queries, counts and refusals.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from recall.eval import synthetic


class _FixedDate(date):
    """`date` with a fixed today, so the expired documents' `valid_until` does not move."""

    @classmethod
    def today(cls) -> _FixedDate:
        return cls(2026, 12, 9)


def _tree_digest(root: Path) -> str:
    """Every file's path and bytes, with Windows line endings read as the POSIX ones they are."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _generate(root: Path) -> synthetic.SyntheticCorpus:
    return synthetic.generate(
        root, n_answerable=5, n_unanswerable=4, n_successor=3, n_abstain=2,
        n_filler_chunks=7, filler_chunks_per_file=3, seed=7,
    )


def test_every_step_writes_the_corpus_it_wrote_before_the_split(tmp_path, monkeypatch) -> None:
    """red_proofs.toml#synthetic-generate-step-successor-draw-order"""
    monkeypatch.setattr(synthetic, "date", _FixedDate)
    corpus = _generate(tmp_path / "c")

    assert (corpus.n_files, corpus.n_chunks) == (_N_FILES, _N_CHUNKS)
    assert [q["id"] for q in corpus.queries] == _QUERY_IDS
    assert corpus.queries[9] == _FIRST_SUCCESSOR_QUERY
    assert json.loads(corpus.queries_path.read_text(encoding="utf-8")) == corpus.queries
    assert _tree_digest(corpus.root) == _TREE_DIGEST


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_answerable": -1}, "n_answerable must be a nonnegative integer"),
        ({"n_filler_chunks": 1.5}, "n_filler_chunks must be a nonnegative integer"),
        ({"filler_chunks_per_file": 0}, "filler_chunks_per_file must be a positive integer"),
        ({"n_unanswerable": 10_000}, None),
    ],
)
def test_each_count_is_refused_before_the_root_is_touched(tmp_path, kwargs, message) -> None:
    capacity = len(synthetic._OFFTOPIC_SUBJECTS) * len(synthetic._OFFTOPIC_TEMPLATES)
    if message is None:
        message = (
            f"n_unanswerable=10000 exceeds the {capacity} distinct off-topic queries available; "
            f"add subjects to _OFFTOPIC_SUBJECTS rather than reusing one, since duplicate gap "
            f"queries would understate the variance of any rate measured on them"
        )
    with pytest.raises(ValueError) as caught:
        synthetic.generate(tmp_path / "c", **kwargs)
    assert str(caught.value) == message
    assert not (tmp_path / "c").exists()


def test_a_filler_paragraph_outside_the_one_chunk_band_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(synthetic, "DEFAULT_MAX_CHARS", 100)
    with pytest.raises(AssertionError) as caught:
        synthetic.generate(tmp_path / "c", n_answerable=0, n_unanswerable=0, n_successor=0,
                           n_abstain=0, n_filler_chunks=1, seed=7)
    assert str(caught.value) == _FILLER_REFUSAL


#: Observed from `generate` before the split.
_N_FILES = 16
_N_CHUNKS = 20
_QUERY_IDS = [
    "a0000", "a0001", "a0002", "a0003", "a0004", "u0000", "u0001", "u0002", "u0003",
    "s0000", "s0001", "s0002", "x0000", "x0001",
]
_FIRST_SUCCESSOR_QUERY = {
    "id": "s0000",
    "query": "what is the retry budget for cobalt-vault-0005",
    "trust": True,
    "expect": "successor",
    "stale_ids": ["pairs/cobalt-vault-0005_v1.md:0"],
    "successor_ids": ["pairs/cobalt-vault-0005_v2.md:0"],
    "subject": "cobalt-vault-0005",
}
_TREE_DIGEST = "31e763782a74b14390e739c2e04e0940c323145515016c00746a73236ee8a9a4"
_FILLER_REFUSAL = (
    "filler paragraph is 476 chars, outside the one-chunk band (50.0, 100) — it would not "
    "map 1:1 to chunks and the reported corpus size would be wrong"
)
