"""The opt-in vision re-rank of image memories (`recall.vision_rerank`), offline.

Every test fakes the transport: no test here calls a provider.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from http.client import IncompleteRead
from pathlib import Path
from typing import Any

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402 (after the skip that guards the optional Pillow import)

from recall.multimodal import MULTIMODAL_TENANT  # noqa: E402 (after the Pillow skip, as above)
from recall.types import IMAGE_RECORD_TYPE, Chunk, ScoredChunk  # noqa: E402 (after the Pillow skip, as above)
from recall.vision_rerank import (  # noqa: E402 (after the Pillow skip, as above)
    VisionReranker,
    VisionRerankRateLimited,
    borda_merge,
    candidate_orders,
    validated_ranking,
    vision_reranker_for,
)

_COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]


def _image_hit(root: Path, n: int, score: float) -> ScoredChunk:
    path = root / f"img{n}.png"
    Image.new("RGB", (40, 30), _COLOURS[n % len(_COLOURS)]).save(path)
    metadata = {
        "record_type": IMAGE_RECORD_TYPE,
        "media_type": "image/png",
        "media_byte_size": path.stat().st_size,
        "object_uri": path.as_uri(),
        "content_digest": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tenant_id": MULTIMODAL_TENANT,
    }
    return ScoredChunk(chunk=Chunk(id=f"image:{n}", source=f"img{n}.png", text="", metadata=metadata), score=score)


def _text_hit(n: int, score: float) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=f"text:{n}", source=f"t{n}.md", text="words", metadata={}), score=score)


class _Fake:
    """Records every body and answers with `reply` (a string, or a callable of the body)."""

    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, body: dict[str, Any]) -> str:
        self.bodies.append(body)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply(body) if callable(self.reply) else self.reply


def _images_in(body: dict[str, Any]) -> list[str]:
    return [part["image_url"]["url"] for part in body["messages"][1]["content"] if part["type"] == "image_url"]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path


def test_validated_ranking_accepts_only_a_clean_ranking() -> None:
    """Invariant: a reply reorders only when it is a non-empty ranking of distinct in-range numbers.

    Red proof: red_proofs.toml#vision-rerank-accepts-repeated-numbers.
    """
    assert validated_ranking('{"ranking": [3, 1]}', 5) == [3, 1]
    assert validated_ranking('```json\n{"ranking": [2]}\n```', 5) == [2]
    for bad in ('{"ranking": []}', '{"ranking": [1, 1]}', '{"ranking": [6]}', '{"ranking": [0]}',
                '{"ranking": [true]}', '{"ranking": "1"}', "no json", '["ranking"]'):
        assert validated_ranking(bad, 5) is None, bad


def test_borda_merge_with_one_ranking_is_its_top_then_the_incoming_order() -> None:
    """Invariant: one answer puts its ranked candidates first and keeps the rest in incoming order.

    Red proof: red_proofs.toml#vision-rerank-borda-unranked-reversed.
    """
    assert borda_merge(5, [[3, 1]]) == [2, 0, 1, 3, 4]
    assert borda_merge(4, [[1, 2], [2, 1], [2, 3]]) == [1, 0, 2, 3]
    assert borda_merge(3, [[2, 1], [1, 2]]) == [0, 1, 2]


def test_rerank_reorders_image_hits_and_never_changes_a_score(root: Path) -> None:
    """Invariant: the model's ranking reorders the hits, and every hit keeps its own score object.

    Red proof: red_proofs.toml#vision-rerank-ignores-the-answer.
    """
    hits = [_image_hit(root, n, 0.9 - n / 100) for n in range(4)]
    reranker = VisionReranker(model="m", transport=_Fake('{"ranking": [3, 1]}'), object_root=root.as_uri())
    out = reranker.rerank("where?", list(hits))
    assert [h.chunk.id for h in out] == ["image:2", "image:0", "image:1", "image:3"]
    assert {h.chunk.id: h.score for h in out} == {h.chunk.id: h.score for h in hits}
    assert reranker.stats == {"calls": 1, "reordered": 1}


@pytest.mark.parametrize("reply", [
    OSError("connection reset"),
    TimeoutError("slow"),
    VisionRerankRateLimited("ceiling"),
    '{"ranking": []}',
    "I cannot help with that.",
], ids=["transport", "timeout", "rate-limited", "empty-ranking", "refusal"])
def test_rerank_keeps_the_incoming_order_on_every_failure(root: Path, reply: Any) -> None:
    """Invariant: a failed call never drops or reorders a hit.

    Red proof: red_proofs.toml#vision-rerank-failure-returns-nothing.
    """
    hits = [_image_hit(root, n, 0.5) for n in range(3)]
    out = VisionReranker(model="m", transport=_Fake(reply), object_root=root.as_uri()).rerank("q", list(hits))
    assert out == hits


def test_text_hits_are_never_sent_and_keep_their_place(root: Path) -> None:
    """Invariant: only image memories under the object root reach the provider; others keep their slot.

    Red proof: red_proofs.toml#vision-rerank-sends-outside-the-root.
    """
    outside = root / "outside"
    outside.mkdir()
    inside = root / "inside"
    inside.mkdir()
    hits = [_image_hit(inside, 0, 0.9), _text_hit(1, 0.8), _image_hit(inside, 2, 0.7), _image_hit(outside, 3, 0.6)]
    fake = _Fake('{"ranking": [2, 1]}')
    out = VisionReranker(model="m", transport=fake, object_root=inside.as_uri()).rerank("q", list(hits))
    assert len(_images_in(fake.bodies[0])) == 2
    assert [h.chunk.id for h in out] == ["image:2", "text:1", "image:0", "image:3"]


def test_hits_beyond_the_pool_are_untouched(root: Path) -> None:
    """Invariant: only the first POOL hits are candidates; the tail keeps its order.

    Red proof: red_proofs.toml#vision-rerank-pool-widened.
    """
    hits = [_image_hit(root, n, 1.0 - n / 100) for n in range(22)]
    fake = _Fake('{"ranking": [20]}')
    out = VisionReranker(model="m", transport=fake, object_root=root.as_uri()).rerank("q", list(hits))
    assert len(_images_in(fake.bodies[0])) == 20
    assert out[0].chunk.id == "image:19"
    assert [h.chunk.id for h in out[20:]] == ["image:20", "image:21"]


def test_three_orders_map_each_answer_back_to_the_right_candidate(root: Path) -> None:
    """Invariant: with three shuffled orders, a model that always prefers the same photo ranks it first.

    Red proof: red_proofs.toml#vision-rerank-orders-not-mapped-back.
    """
    from recall.manifest import local_path_for
    from recall.vision_rerank import _jpeg_data_url

    hits = [_image_hit(root, n, 0.5) for n in range(5)]
    target = _jpeg_data_url(hits[3], local_path_for(root.as_uri(), resolve=False), principal="")

    def prefer_target(body: dict[str, Any]) -> str:
        return json.dumps({"ranking": [_images_in(body).index(target) + 1]})

    fake = _Fake(prefer_target)
    out = VisionReranker(model="m", transport=fake, object_root=root.as_uri(), orders=3).rerank("q", list(hits))
    assert len(fake.bodies) == 3
    assert len({tuple(_images_in(b)) for b in fake.bodies}) > 1
    assert out[0].chunk.id == "image:3"


def test_candidate_orders_are_seeded_by_the_query_in_any_process() -> None:
    """Invariant: a repeated query is shown the same orders, in this process and in a fresh one.

    Red proof: red_proofs.toml#vision-rerank-orders-unseeded.
    """
    here = candidate_orders("where is my bike?", 20, 3)
    assert candidate_orders("where is my bike?", 20, 3) == here
    assert candidate_orders("where is my car?", 20, 3) != here
    assert candidate_orders("q", 5, 1) == [[0, 1, 2, 3, 4]]
    code = "from recall.vision_rerank import candidate_orders as c; print(c('where is my bike?', 20, 3))"
    fresh = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env=os.environ | {"PYTHONHASHSEED": "123"})
    assert json.loads(fresh.stdout.replace("'", '"')) == here


def test_vision_reranker_for_is_off_unless_named_and_on_the_image_tenant(root: Path) -> None:
    """Invariant: the re-rank wraps a search only on the image tenant with a model named.

    Red proof: red_proofs.toml#vision-rerank-on-every-tenant.
    """
    inner = object()
    env = {"RECALL_VISION_RERANK": "openai/gpt-6-luna", "RECALL_MULTIMODAL_OBJECT_ROOT": root.as_uri()}
    fake = _Fake("{}")
    assert vision_reranker_for(MULTIMODAL_TENANT, {}, inner, transport=fake) is inner
    assert vision_reranker_for("memory", env, inner, transport=fake) is inner
    wrapped = vision_reranker_for(MULTIMODAL_TENANT, env, inner, transport=fake)
    assert isinstance(wrapped, VisionReranker) and wrapped.inner is inner and wrapped.orders == 1
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        vision_reranker_for(MULTIMODAL_TENANT, env, None)
    with pytest.raises(ValueError, match="RECALL_MULTIMODAL_OBJECT_ROOT"):
        vision_reranker_for(MULTIMODAL_TENANT, {"RECALL_VISION_RERANK": "m"}, None, transport=fake)
    with pytest.raises(ValueError, match="1 or 3"):
        vision_reranker_for(MULTIMODAL_TENANT, env | {"RECALL_VISION_RERANK_ORDERS": "2"}, None, transport=fake)


class _TenantStore:
    def __init__(self, tenant: str) -> None:
        self.tenant = tenant
        self.generation_id = "gen-1"

    @contextmanager
    def snapshot(self) -> Iterator[str]:
        yield self.generation_id


def test_trusted_retrieval_keeps_the_baseline_reranker(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep hosted ranking outside the shared retrieval path used by the trust and evidence gates.

    Red proof: red_proofs.toml#vision-rerank-not-wired.
    """
    from recall.application.retrieval import _retrieve_trusted

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    env = {"RECALL_VISION_RERANK": "m", "RECALL_MULTIMODAL_OBJECT_ROOT": root.as_uri(), "OPENROUTER_API_KEY": "k"}
    seen: dict[str, object] = {}

    def record(store: _TenantStore, embedder: object, query: str, **kwargs: Any) -> dict[str, Any]:
        seen[store.tenant] = kwargs["reranker"]
        return {}

    for tenant in (MULTIMODAL_TENANT, "memory"):
        _retrieve_trusted(
            _TenantStore(tenant),
            object(),
            "where is it",
            None,
            5,
            None,
            None,
            env=env,
            reranker_builder=lambda *_args, **_kwargs: None,
            admission_factory=lambda _profile: nullcontext(),
            trusted_search_fn=record,
        )
    assert seen[MULTIMODAL_TENANT] is None
    assert seen["memory"] is None


def test_a_server_refuses_to_start_with_the_re_rank_half_configured(root: Path) -> None:
    """Invariant: a missing key or object root is refused at startup, not on the first image search.

    Red proof: red_proofs.toml#vision-rerank-not-checked-at-startup.
    """
    from recall_mcp.settings import _validate_runtime_options

    def refusal(env: dict[str, str]) -> str:
        try:
            _validate_runtime_options(env)
        except ValueError as exc:
            return str(exc)
        return "started"

    assert refusal({}) == "started"
    assert "RECALL_MULTIMODAL_OBJECT_ROOT" in refusal({"RECALL_VISION_RERANK": "m", "OPENROUTER_API_KEY": "k"})
    assert "OPENROUTER_API_KEY" in refusal({"RECALL_VISION_RERANK": "m", "RECALL_MULTIMODAL_OBJECT_ROOT": root.as_uri()})



def test_private_original_requires_a_principal_before_rank_preparation(root: Path) -> None:
    """Red proof: red_proofs.toml#vision-rerank-private-original-admitted."""
    hit = _image_hit(root, 1, 0.9)
    private = replace(hit, chunk=replace(hit.chunk, metadata={**hit.chunk.metadata, "access_policy": "private"}))
    other = _image_hit(root, 2, 0.8)
    fake = _Fake('{"ranking": [2, 1]}')
    reranker = VisionReranker(model="m", transport=fake, object_root=root.as_uri())

    assert reranker.rerank("q", [private, other]) == [private, other]
    assert fake.bodies == []


def test_original_must_match_the_indexed_digest(root: Path) -> None:
    """Red proof: red_proofs.toml#vision-rerank-original-digest-ignored."""
    hit = _image_hit(root, 0, 0.9)
    other = _image_hit(root, 1, 0.8)
    mismatched = replace(hit, chunk=replace(hit.chunk, metadata={**hit.chunk.metadata, "content_digest": "0" * 64}))
    fake = _Fake('{"ranking": [2, 1]}')
    reranker = VisionReranker(model="m", transport=fake, object_root=root.as_uri())

    assert reranker.rerank("q", [mismatched, other]) == [mismatched, other]
    assert fake.bodies == []


def test_nonlocal_root_is_rejected_at_startup() -> None:
    """Red proof: red_proofs.toml#vision-rerank-nonlocal-root-accepted."""
    from recall_mcp.settings import _validate_runtime_options

    with pytest.raises(ValueError, match="file://"):
        _validate_runtime_options({
            "RECALL_VISION_RERANK": "m",
            "OPENROUTER_API_KEY": "k",
            "RECALL_MULTIMODAL_OBJECT_ROOT": "s3://example-bucket/originals/",
        })


def test_decoder_refusal_keeps_the_incoming_order(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#vision-rerank-decoder-refusal-escapes."""
    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    fake = _Fake('{"ranking": [2, 1]}')
    reranker = VisionReranker(model="m", transport=fake, object_root=root.as_uri())

    def refused(*_args: object, **_kwargs: object) -> None:
        raise Image.DecompressionBombError("decoder refused")

    monkeypatch.setattr(Image, "open", refused)
    try:
        assert reranker.rerank("q", hits) == hits
    except Image.DecompressionBombError as exc:
        raise AssertionError("The decoder refusal escaped the optional ranker") from exc
    assert fake.bodies == []


@pytest.mark.parametrize("response", [b'{"choices": [{"message": null}]}', None], ids=["null-message", "short-body"])
def test_failed_provider_response_keeps_the_incoming_order(
    root: Path, monkeypatch: pytest.MonkeyPatch, response: bytes | None
) -> None:
    """Red proof: red_proofs.toml#vision-rerank-provider-failure-escapes."""
    import recall.vision_rerank as vision

    class Response(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            if response is None:
                raise IncompleteRead(b"")
            return super().read(size)

    monkeypatch.setattr(vision.NO_REDIRECT_OPENER, "open", lambda *_a, **_k: Response(response or b""))
    monkeypatch.setattr(vision, "_RATE_GATE", vision.CallRateGate(vision.RATE_VARIABLE, "vision", VisionRerankRateLimited))
    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    reranker = VisionReranker(model="m", transport=vision.openrouter_transport("k"), object_root=root.as_uri())
    try:
        assert reranker.rerank("q", hits) == hits
    except (AttributeError, IncompleteRead) as exc:
        raise AssertionError("The provider failure escaped the optional ranker") from exc


def test_provider_response_read_has_a_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#vision-rerank-provider-read-is-unbounded."""
    import recall.vision_rerank as vision

    sizes = []

    class Response(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            sizes.append(size)
            return super().read(size)

    payload = b'{"choices":[{"message":{"content":"{}"}}]}'
    monkeypatch.setattr(vision.NO_REDIRECT_OPENER, "open", lambda *_a, **_k: Response(payload))
    monkeypatch.setattr(vision, "_RATE_GATE", vision.CallRateGate(vision.RATE_VARIABLE, "vision", VisionRerankRateLimited))
    assert vision.openrouter_transport("k")({}) == "{}"
    assert 0 < sizes[0] <= 65_537


def test_three_orders_keep_incoming_order_when_a_call_fails(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: red_proofs.toml#vision-rerank-accepts-partial-orders."""
    import recall.vision_rerank as vision

    monkeypatch.setattr(vision, "candidate_orders", lambda *_a: [[0, 1], [1, 0], [1, 0]])
    hit_one, hit_two = [_image_hit(root, i, 0.9) for i in range(2)]
    reranker = VisionReranker(model="m", transport=_Fake(""), object_root=root.as_uri(), orders=3)
    monkeypatch.setattr(reranker, "_ask", lambda _q, _images, order: [2, 1] if order == [0, 1] else None)

    assert reranker.rerank("q", [hit_one, hit_two]) == [hit_one, hit_two]


def test_vision_rate_setting_cannot_reset_process_history(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#vision-rerank-rate-setting-can-change."""
    import recall.vision_rerank as vision

    monkeypatch.setattr(vision, "_RATE_GATE", vision.CallRateGate(vision.RATE_VARIABLE, "vision", VisionRerankRateLimited))
    env = {
        "RECALL_VISION_RERANK": "m",
        "OPENROUTER_API_KEY": "k",
        "RECALL_MULTIMODAL_OBJECT_ROOT": root.as_uri(),
        vision.RATE_VARIABLE: "1",
    }
    vision_reranker_for(MULTIMODAL_TENANT, env, None)
    vision_reranker_for(MULTIMODAL_TENANT, env | {vision.RATE_VARIABLE: "1.0"}, None)
    with pytest.raises(ValueError, match=vision.RATE_VARIABLE):
        vision_reranker_for(MULTIMODAL_TENANT, env | {vision.RATE_VARIABLE: "2"}, None)



def test_a_search_the_rate_gate_refuses_reads_no_original(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#vision-rerank-asks-the-rate-gate-before-decoding`."""
    import recall.vision_rerank as vision

    gate = vision.CallRateGate(vision.RATE_VARIABLE, "vision", VisionRerankRateLimited)
    gate.configure(1)
    gate.take()
    monkeypatch.setattr(vision, "_RATE_GATE", gate)
    read: list[object] = []
    monkeypatch.setattr(vision, "_jpeg_data_url", lambda hit, *_args: read.append(hit))
    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    fake = _Fake('{"ranking": [2, 1]}')

    assert VisionReranker(model="m", transport=fake, object_root=root.as_uri()).rerank("q", hits) == hits
    assert read == []
    assert fake.bodies == []


def test_nonregular_original_is_skipped(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#vision-rerank-nonregular-descriptor-admitted."""
    from types import SimpleNamespace

    import recall.image_evidence as images

    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    fake = _Fake('{"ranking": [2, 1]}')
    reranker = VisionReranker(model="m", transport=fake, object_root=root.as_uri())
    monkeypatch.setattr(images, "stat", SimpleNamespace(S_ISREG=lambda _mode: False))

    assert reranker.rerank("q", hits) == hits
    assert fake.bodies == []


def test_decode_budget_is_checked_before_thumbnail(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#vision-rerank-decode-budget-ignored."""
    import recall.vision_rerank as vision

    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    fake = _Fake('{"ranking": [2, 1]}')
    reranker = VisionReranker(model="m", transport=fake, object_root=root.as_uri())
    monkeypatch.setattr(vision, "MAX_DECODE_PIXELS", 100, raising=False)

    assert reranker.rerank("q", hits) == hits
    assert fake.bodies == []



def test_vision_request_asks_for_no_more_ranks_than_candidates(root: Path) -> None:
    """Red proof: red_proofs.toml#vision-rerank-rank-count-exceeds-shortlist."""
    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    fake = _Fake('{"ranking": [2, 1]}')
    reranker = VisionReranker(model="m", transport=fake, object_root=root.as_uri())

    reranker.rerank("q", hits)

    prompt = fake.bodies[0]["messages"][1]["content"][-1]["text"]
    assert "the numbers of the 2 candidates" in prompt


@pytest.mark.parametrize("error", [KeyError("message"), IndexError("choice"), TypeError("response")],
                         ids=["missing-field", "missing-choice", "unexpected-shape"])
def test_custom_transport_shape_error_preserves_order(root: Path, error: Exception) -> None:
    """Red proof: red_proofs.toml#vision-rerank-custom-transport-fallback-lost."""
    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    reranker = VisionReranker(model="m", transport=_Fake(error), object_root=root.as_uri())
    try:
        ranked = reranker.rerank("q", hits)
    except (KeyError, IndexError, TypeError):
        ranked = None
    assert ranked == hits


def test_provider_ignores_a_reply_with_incomplete_http_framing(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: red_proofs.toml#vision-rerank-incomplete-http-framing-accepted."""
    from http.client import HTTPResponse

    import recall.vision_rerank as vision

    payload = json.dumps({"choices": [{"message": {"content": '{"ranking": [2, 1]}'}}]}).encode()
    newline = chr(13) + chr(10)
    headers = newline.join(("HTTP/1.1 200 OK", f"Content-Length: {len(payload) + 10}", "", "")).encode()

    class MemorySocket:
        def makefile(self, _mode: str) -> io.BytesIO:
            return io.BytesIO(headers + payload)

    def fake_open(*_args: object, **_kwargs: object) -> HTTPResponse:
        response = HTTPResponse(MemorySocket())
        response.begin()
        return response

    monkeypatch.setattr(vision.NO_REDIRECT_OPENER, "open", fake_open)
    monkeypatch.setattr(vision, "_RATE_GATE", vision.CallRateGate(vision.RATE_VARIABLE, "vision", VisionRerankRateLimited))
    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    reranker = VisionReranker(model="m", transport=vision.openrouter_transport("k"), object_root=root.as_uri())

    assert reranker.rerank("q", hits) == hits



@pytest.mark.parametrize(
    "reply",
    [
        '```json\n{"ranking": [2]}',
        '```json\n{"ranking": [2]}\n```\nThe next answer follows.',
    ],
    ids=["unfinished-fence", "trailing-text"],
)
def test_ranking_requires_a_complete_fenced_reply(reply: str) -> None:
    """Red proof: red_proofs.toml#vision-rerank-incomplete-fence-accepted."""
    assert validated_ranking(reply, 2) is None


def test_vision_ranking_reports_process_metrics_across_instances(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: red_proofs.toml#vision-rerank-omits-process-metrics."""
    import recall.vision_rerank as vision
    from recall.observability import Metrics

    metrics = Metrics()
    monkeypatch.setattr(vision, "METRICS", metrics, raising=False)
    hits = [_image_hit(root, i, 0.9) for i in range(2)]
    for reply in (VisionRerankRateLimited("busy"), OSError("offline"), "invalid", '{"ranking": [2, 1]}'):
        VisionReranker(model="m", transport=_Fake(reply), object_root=root.as_uri()).rerank("q", hits)

    prefix = "recall_vision_rerank_events_total"
    assert metrics.snapshot()["counters"] == {
        f"{prefix}{{event=calls}}": 4,
        f"{prefix}{{event=failed_rate_limited}}": 1,
        f"{prefix}{{event=failed_transport}}": 1,
        f"{prefix}{{event=failed_validation}}": 1,
        f"{prefix}{{event=reordered}}": 1,
    }
