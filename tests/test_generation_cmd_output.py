"""What each `recall generation` subcommand prints and how it exits, against a manager double.

These pin the operator facing lines of `recall.cli_commands.generation_cmd._cmd_generation`, one
subcommand branch at a time, so a change to how the command is dispatched cannot change a line a
refresh script parses or an exit an operator scripts against. No database: the manager, the
promotion module and the build are doubles, and every assertion is a literal observed line.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import recall.generations as generations
from recall.cli_commands import generation_cmd
from recall.cli_commands.generation_cmd import _cmd_generation


class _Manager:
    """The slice of `GenerationManager` the CLI touches, recording what it was asked."""

    instances: list["_Manager"] = []
    stated: int = 3
    retracted: int = 0
    collected: tuple[str, ...] = ()
    held: dict[str, str] = {}

    def __init__(self, dsn: str, tenant: str, **_: object) -> None:
        self.dsn, self.tenant_id = dsn, tenant
        self.environment = "development"
        self.last_stated_facts = 0
        self.last_state_changes: dict[str, int] | None = {}
        self.last_gc_facts_retracted = _Manager.retracted
        self.calls: list[str] = []
        _Manager.instances.append(self)

    def holds(self) -> dict[str, str]:
        return dict(_Manager.held)

    def list_generations(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                generation_id=gid,
                state=SimpleNamespace(value=state),
                pipeline_fingerprint=f"pipe_{gid}",
                corpus_fingerprint=f"corp_{gid}",
            )
            for gid, state in (("gen_a", "active"), ("gen_b", "retired"))
        ]

    def hold(self, generation_id: str, reason: str) -> None:
        self.calls.append(f"hold {generation_id} {reason}")

    def release_hold(self, generation_id: str) -> None:
        from recall.generation_types import InvalidGenerationTransition

        if generation_id == "gen_free":
            raise InvalidGenerationTransition("gen_free holds nothing")
        self.calls.append(f"release {generation_id}")

    def active_generation_id(self) -> str:
        return "gen_active"

    def record_stated_facts(self, generation_id: str) -> int:
        self.calls.append(f"stated {generation_id}")
        return _Manager.stated

    def gc(self, *, retention_days: int, retain_previous: int) -> tuple[str, ...]:
        self.calls.append(f"gc {retention_days} {retain_previous}")
        return _Manager.collected

    def collected_generation_ids(self) -> set[str]:
        return {"gen_earlier"}

    def _connect(self) -> nullcontext[object]:
        return nullcontext(object())

    def _load_identity(self, _conn: object, _generation_id: str) -> tuple[None, SimpleNamespace]:
        identity = SimpleNamespace(model="hashing", dimension=16, profile_id=None, profile_fingerprint=None)
        return None, SimpleNamespace(embedder=identity)

    def validate(self, generation_id: str) -> SimpleNamespace:
        return SimpleNamespace(generation_id=generation_id, sources=4, chunks=17)

    def abandon(self, generation_id: str, reason: str) -> None:
        self.calls.append(f"abandon {generation_id} {reason}")


@pytest.fixture(autouse=True)
def _manager(monkeypatch):
    monkeypatch.setenv("RECALL_AUTO_CALIBRATE", "off")
    monkeypatch.setattr(generations, "GenerationManager", _Manager)
    _Manager.instances = []
    _Manager.stated, _Manager.retracted, _Manager.collected = 3, 0, ()
    _Manager.held = {}


def _args(command: str, **values: object) -> argparse.Namespace:
    values.setdefault("generation_cmd", command)
    return argparse.Namespace(dsn="postgresql://x", tenant="t-docs", embedder="hashing", **values)


def _exit_message(args: argparse.Namespace) -> str | None:
    """What `_cmd_generation(args)` exits with, or None when it returns."""
    try:
        _cmd_generation(args)
    except SystemExit as exc:
        return str(exc)
    return None


def _run(capsys, command: str, **values: object) -> str:
    _cmd_generation(_args(command, **values))
    captured = capsys.readouterr()
    assert captured.err == ""
    return captured.out


def test_the_bookkeeping_subcommands_print_their_lines(capsys) -> None:
    """Red proof: red_proofs.toml#generation-cmd-list-drops-the-hold"""
    _Manager.held = {"gen_b": "pinned by an experiment"}
    assert _run(capsys, "list") == (
        "gen_a active             pipeline=pipe_gen_a corpus=corp_gen_a\n"
        "gen_b retired            pipeline=pipe_gen_b corpus=corp_gen_b "
        "held='pinned by an experiment'\n"
    )
    assert _run(capsys, "hold", generation_id="gen_b", reason="audit") == (
        "held gen_b; gc keeps it until `recall generation release`\n"
    )
    assert _run(capsys, "release", generation_id="gen_b") == (
        "released gen_b; the next gc may collect it\n"
    )
    assert _run(capsys, "validate", generation_id="gen_b") == "ready gen_b: 4 sources, 17 chunks\n"
    assert _run(capsys, "abandon", generation_id="gen_b", reason="never promoted") == (
        "abandoned gen_b; `recall generation gc` can now reclaim it\n"
    )
    assert _run(capsys, "stated-facts", generation_id=None) == (
        "stated facts: 3 recorded for gen_active\n"
    )
    assert [call for m in _Manager.instances for call in m.calls] == [
        "hold gen_b audit",
        "release gen_b",
        "abandon gen_b never promoted",
        "stated gen_active",
    ]


def test_a_refused_release_and_a_failed_stated_facts_exit_with_their_reason(capsys) -> None:
    """Red proof: red_proofs.toml#generation-cmd-stated-facts-prints-a-negative-count"""
    refused = _exit_message(_args("release", generation_id="gen_free"))
    assert refused == "not released: gen_free holds nothing"
    assert capsys.readouterr().out == ""

    _Manager.stated = -1
    failed = _exit_message(_args("stated-facts", generation_id="gen_x"))
    assert failed == "recording the stated facts failed; see the warning above"
    assert capsys.readouterr().out == "stated facts: 0 recorded for gen_x\n"


def test_a_gc_that_gave_up_behind_an_erasure_exits_with_its_reason(monkeypatch, capsys) -> None:
    """Red proof: red_proofs.toml#generation-cmd-gc-hides-a-refusal"""
    import recall.generation_rescue_store as rescue
    from recall.generation_types import InvalidGenerationTransition

    def refuse(_manager: _Manager, **_limits: int) -> tuple[str, ...]:
        raise InvalidGenerationTransition("an erasure did not end in time")

    monkeypatch.setattr(_Manager, "gc", refuse)
    monkeypatch.setattr(rescue, "remove_artifacts", lambda _ids: 0)

    refused = _exit_message(_args("gc", retention_days=7, retain_previous=2))

    assert refused == "not collected: an erasure did not end in time"
    assert capsys.readouterr().out == ""


def test_gc_reports_holds_artifacts_and_retractions(monkeypatch, capsys) -> None:
    """Red proof: red_proofs.toml#generation-cmd-gc-hides-a-failed-retraction"""
    import recall.generation_rescue_store as rescue
    from recall.atomic_rescue import AtomicRescueArtifactError

    removals: list[set[str]] = []

    def remove_fails(ids: set[str]) -> int:
        removals.append(ids)
        raise AtomicRescueArtifactError("the root is read only")

    monkeypatch.setattr(rescue, "remove_artifacts", remove_fails)
    _Manager.collected, _Manager.retracted = ("gen_old", "gen_older"), -1
    _Manager.held = {"gen_z": "z reason", "gen_h": "h reason"}
    assert _run(capsys, "gc", retention_days=7, retain_previous=2) == (
        "collected 2 generation(s): gen_old, gen_older\n"
        "held, not collected: gen_h (h reason)\n"
        "held, not collected: gen_z (z reason)\n"
        "WARNING: the root is read only; the next gc removes them\n"
        "WARNING: retracting the facts of the collected generations failed; the next gc retries it\n"
    )
    assert removals == [{"gen_old", "gen_older", "gen_earlier"}]

    monkeypatch.setattr(rescue, "remove_artifacts", lambda ids: 2)
    _Manager.collected, _Manager.retracted, _Manager.held = ("gen_old",), 4, {}
    assert _run(capsys, "gc", retention_days=1, retain_previous=0) == (
        "collected 1 generation(s): gen_old\n"
        "removed 2 atomic rescue artifact(s) of the collected generation(s)\n"
        "retracted 4 fact(s) whose memos no generation holds any more\n"
    )

    monkeypatch.setattr(rescue, "remove_artifacts", lambda ids: 0)
    _Manager.collected, _Manager.retracted = (), 0
    assert _run(capsys, "gc", retention_days=7, retain_previous=2) == (
        "collected 0 generation(s): (none)\n"
    )


def test_promote_and_rollback_print_the_rescue_the_target_and_the_stated_facts(
    monkeypatch, capsys
) -> None:
    """Red proof: red_proofs.toml#generation-cmd-rollback-skips-stated-facts"""
    import recall.application.generation_promotion as promotion

    monkeypatch.setattr(generation_cmd, "_rescue_embedder", lambda name: f"embedder:{name}")
    seen: list[tuple[object, ...]] = []

    def promote(manager, generation_id, embedder, *, unsafe_development, on_step):  # noqa: ANN001, ANN202 (a double of the promotion module's signature)
        seen.append(("promote", generation_id, embedder, unsafe_development))
        on_step("rescue", generation_id)
        on_step("promote", generation_id)
        manager.last_stated_facts = 5
        return "/artifacts/gen_new"

    def rollback(manager, embedder, *, on_step):  # noqa: ANN001, ANN202 (a double of the promotion module's signature)
        seen.append(("rollback", embedder))
        manager.last_stated_facts = -1
        return "gen_previous", ""

    monkeypatch.setattr(promotion, "promote", promote)
    monkeypatch.setattr(promotion, "rollback", rollback)

    assert _run(
        capsys, "promote", generation_id="gen_new", unsafe_development_promotion=True
    ) == (
        "atomic rescue: /artifacts/gen_new\n"
        "active generation: gen_new\n"
        "stated facts: 5 recorded\n"
    )
    assert _run(capsys, "rollback") == (
        "active generation: gen_previous\n"
        "WARNING: recording the facts the memos state failed; "
        "retry `recall --tenant TENANT generation stated-facts GENERATION_ID` with "
        "tenant 't-docs' and generation 'gen_previous', using the same database selection\n"
    )
    assert seen == [
        ("promote", "gen_new", "embedder:hashing", True),
        ("rollback", "embedder:hashing"),
    ]


@pytest.mark.parametrize("command", ["promote", "rollback"])
@pytest.mark.parametrize(
    ("counts", "line"),
    [
        ({"added": 2, "state_changed": 1}, "state changes: 2 added, 1 state changed"),
        (None, "WARNING: recording what this activation changed failed; the log says why"),
    ],
    ids=["recorded", "failed"],
)
def test_an_activation_prints_what_it_changed(command, counts, line, monkeypatch, capsys) -> None:
    """Red proof: red_proofs.toml#generation-cmd-promote-skips-state-changes and
    red_proofs.toml#generation-cmd-rollback-skips-state-changes."""
    import recall.application.generation_promotion as promotion

    def promote(manager, generation_id, embedder, *, unsafe_development, on_step):  # noqa: ANN001, ANN202 (a double of the promotion module's signature)
        manager.last_state_changes = counts
        return None

    def rollback(manager, embedder, *, on_step):  # noqa: ANN001, ANN202 (a double of the promotion module's signature)
        manager.last_state_changes = counts
        return "gen_previous", None

    monkeypatch.setattr(promotion, "promote", promote)
    monkeypatch.setattr(promotion, "rollback", rollback)
    output = _run(capsys, command, generation_id="gen_new", unsafe_development_promotion=False)
    assert output.splitlines()[-1] == line


@pytest.mark.parametrize("command", ["promote", "rollback"])
def test_stated_facts_retry_preserves_the_activation_target(command, monkeypatch, capsys) -> None:
    """Red proof: red_proofs.toml#generation-stated-facts-retry-target."""
    import recall.application.generation_promotion as promotion

    def promote(manager, generation_id, embedder, *, unsafe_development, on_step):  # noqa: ANN001, ANN202 (a double of the promotion module's signature)
        manager.last_stated_facts = -1
        return None

    def rollback(manager, embedder, *, on_step):  # noqa: ANN001, ANN202 (a double of the promotion module's signature)
        manager.last_stated_facts = -1
        return "gen_previous", None

    monkeypatch.setattr(promotion, "promote", promote)
    monkeypatch.setattr(promotion, "rollback", rollback)
    args = _args(command, generation_id="gen_new", unsafe_development_promotion=False)
    args.dsn = "postgresql://test_operator:fixture_secret@db.invalid/selected"
    _cmd_generation(args)
    output = capsys.readouterr().out
    target = "gen_new" if command == "promote" else "gen_previous"
    assert f"tenant 't-docs' and generation {target!r}, using the same database selection" in output
    assert args.dsn not in output
    assert "fixture_secret" not in output


def _build_args(manifest: str, **values: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "manifest_version_id": None,
        "manifest_sha256": None,
        "manifest_size": None,
        "embedder_provider": "local",
        "embedder_revision": "r1",
        "embedder_artifact_digest": "sha256:abc",
        "unverified_development": True,
        "project": "proj",
        "no_commit_stamp": False,
        "chunker": "text",
        "max_chars": 900,
        "overlap": None,
    }
    defaults.update(values)
    return _args("build", manifest=manifest, **defaults)


def test_the_manifest_pins_are_refused_before_anything_is_read(capsys) -> None:
    """Red proof: red_proofs.toml#generation-cmd-local-manifest-takes-a-version-id"""
    local = _exit_message(_build_args("corpus.json", manifest_version_id="v1"))
    assert local == (
        "--manifest-version-id pins an S3 object version, and a local manifest has none. "
        "Pin a local manifest with --manifest-sha256 and --manifest-size instead."
    )
    assert _Manager.instances == []

    s3 = _exit_message(
        _build_args("s3://bucket/m.json", manifest_version_id="v1", manifest_size=9)
    )
    assert s3 == (
        "an S3 manifest requires --manifest-version-id, --manifest-sha256 and --manifest-size"
    )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("policy", [None, "policy"])
def test_a_build_reads_the_manifest_builds_and_then_reports_drift(
    tmp_path, monkeypatch, capsys, policy
) -> None:
    """Red proof: red_proofs.toml#generation-cmd-build-drops-the-security-policy"""
    from recall.application import generation_build
    import recall.manifest_readers as manifest_module
    from recall.lineage import IndexManifestV1

    events: list[object] = []
    manifest_path = tmp_path / "corpus.json"
    manifest_path.write_bytes(b"manifest bytes")
    monkeypatch.setattr(
        IndexManifestV1, "from_json", classmethod(lambda cls, data: f"manifest<{data!r}>")
    )
    monkeypatch.setattr(manifest_module, "reader_for_manifest", lambda m: f"reader<{m}>")
    monkeypatch.setattr(generation_cmd, "_make_embedder", lambda name: f"embedder<{name}>")
    monkeypatch.setattr(generation_cmd, "load_source_policy", lambda: policy)
    monkeypatch.setattr(
        generation_cmd,
        "access_context_from_environment",
        lambda tenant, *, purpose: f"context<{tenant},{purpose}>",
    )

    def build(manager, manifest, reader, embedder, request, **kwargs):  # noqa: ANN001, ANN003, ANN202 (a double of build_generation)
        events.append(("build", manifest, reader, embedder, sorted(kwargs)))
        events.append(
            (request.chunker, request.max_chars, request.overlap, request.provider,
             request.revision, request.artifact_digest, request.unverified, request.project,
             request.commit_root)
        )
        events.append(kwargs.get("security_policy"))
        events.append(kwargs.get("security_context"))
        return SimpleNamespace(generation_id="gen_built", objects=3, chunks=11, reused_objects=1)

    monkeypatch.setattr(generation_build, "build_generation", build)

    _cmd_generation(_build_args(str(manifest_path)))

    out = capsys.readouterr().out
    assert out == (
        "built gen_built: 3 objects, 11 chunks, 1 objects reused; "
        "run `recall --tenant TENANT generation validate GENERATION_ID` with "
        "tenant 't-docs' and generation 'gen_built', using the same database selection\n"
    )
    from recall.index import DEFAULT_OVERLAP_CHARS

    keywords = ["progress"] if policy is None else ["progress", "security_context", "security_policy"]
    assert events == [
        ("build", "manifest<b'manifest bytes'>", "reader<manifest<b'manifest bytes'>>",
         "embedder<hashing>", keywords),
        ("text", 900, DEFAULT_OVERLAP_CHARS, "local", "r1", "sha256:abc", True, "proj", "."),
        policy,
        None if policy is None else "context<t-docs,indexing>",
    ]


def test_an_s3_build_fetches_the_pinned_manifest_and_wraps_its_reader(monkeypatch, capsys) -> None:
    """Red proof: red_proofs.toml#generation-cmd-s3-reader-unwrapped"""
    from recall.application import generation_build
    import recall.manifest as manifest_module
    from recall.lineage import IndexManifestV1, ManifestObjectV1

    parsed = IndexManifestV1(
        "t-docs", "v7",
        (ManifestObjectV1("s3://bucket/note.md", "v1", "text/markdown", 1, "ab" * 32),),
    )

    class _Base(manifest_module.S3ObjectReader):
        def __init__(self) -> None:
            self.fetched: list[object] = []

        def fetch(self, reference: ManifestObjectV1) -> manifest_module.VerifiedObject:
            self.fetched.append(
                (reference.uri, reference.version_id, reference.media_type, reference.size,
                 reference.sha256)
            )
            return manifest_module.VerifiedObject(reference, b"s3 manifest")

    def parse_manifest(_cls: type, data: bytes) -> IndexManifestV1:
        assert data == b"s3 manifest"
        return parsed

    base = _Base()
    monkeypatch.setattr(
        manifest_module.S3ObjectReader, "from_environment", classmethod(lambda cls: base)
    )
    monkeypatch.setattr(IndexManifestV1, "from_json", classmethod(parse_manifest))
    monkeypatch.setattr(generation_cmd, "_make_embedder", lambda name: "embedder")
    monkeypatch.setattr(generation_cmd, "load_source_policy", lambda: None)
    readers: list[object] = []

    def build(manager, manifest, reader, embedder, request, **kwargs):  # noqa: ANN001, ANN003, ANN202 (a double of build_generation)
        readers.append((manifest, reader))
        return SimpleNamespace(generation_id="gen_s3", objects=1, chunks=2, reused_objects=0)

    monkeypatch.setattr(generation_build, "build_generation", build)

    _cmd_generation(
        _build_args(
            "s3://bucket/m.json", manifest_version_id="v7", manifest_sha256="ab" * 32,
            manifest_size=11, no_commit_stamp=True,
        )
    )

    assert base.fetched == [("s3://bucket/m.json", "v7", "application/json", 11, "ab" * 32)]
    [(manifest, reader)] = readers
    assert manifest is parsed
    assert type(reader).__name__ == "ExtractingS3ObjectReader"
    assert reader._base is base
    assert capsys.readouterr().out == (
        "built gen_s3: 1 objects, 2 chunks, 0 objects reused; "
        "run `recall --tenant TENANT generation validate GENERATION_ID` with "
        "tenant 't-docs' and generation 'gen_s3', using the same database selection\n"
    )


def test_generation_build_validation_hint_preserves_the_selected_tenant(monkeypatch, capsys) -> None:
    """Red proof: red_proofs.toml#generation-build-validation-hint-keeps-tenant"""
    from recall.application import generation_build

    monkeypatch.setattr(generation_cmd, "_read_manifest", lambda *_: (object(), object()))
    monkeypatch.setattr(generation_cmd, "_make_embedder", lambda _name: object())
    monkeypatch.setattr(generation_cmd, "load_source_policy", lambda: None)
    monkeypatch.setattr(
        generation_build,
        "build_generation",
        lambda *_args, **_kwargs: SimpleNamespace(generation_id="gen_built", objects=1, chunks=2, reused_objects=0),
    )

    args = _build_args("corpus.json")
    args.tenant = "team example"
    _cmd_generation(args)

    output = capsys.readouterr().out
    assert "tenant 'team example' and generation 'gen_built', using the same database selection" in output
    assert "`recall --tenant TENANT generation validate GENERATION_ID`" in output


@pytest.mark.parametrize("mode", ["warn", "auto"])
def test_generation_drift_waits_for_validation(monkeypatch, capsys, mode: str) -> None:
    """Red proof: red_proofs.toml#generation-drift-waits-for-validation"""
    from collections.abc import Callable

    import recall.drift as drift
    from recall.application import generation_build

    events: list[str] = []
    probe_embedders: list[object] = []
    recalibration_embedders: list[object] = []

    def make_embedder(name: str) -> SimpleNamespace:
        events.append(f"embedder {name}")
        return SimpleNamespace(embed=None, name="hashing", dim=16)

    def build(*_args: object, **_kwargs: object) -> SimpleNamespace:
        events.append("build: validating")
        return SimpleNamespace(generation_id="gen_built", objects=3, chunks=11, reused_objects=1)

    def validate(_manager: _Manager, generation_id: str) -> SimpleNamespace:
        events.append(f"validate: ready {generation_id}")
        return SimpleNamespace(generation_id=generation_id, sources=3, chunks=11)

    def evaluate(
        _repository: object, *, generation_id: str,
        embedder: SimpleNamespace | Callable[[], SimpleNamespace],
    ) -> SimpleNamespace:
        events.append(f"probe {generation_id}")
        probe_embedders.append(embedder() if callable(embedder) else embedder)
        return SimpleNamespace(needs_action=True, format=lambda: "drift measured")

    def recalibrate(_repository: object, generation_id: str, embedder: object) -> SimpleNamespace:
        events.append(f"auto {generation_id}")
        recalibration_embedders.append(embedder() if callable(embedder) else embedder)
        return SimpleNamespace(action="carried", reason="fixture")

    monkeypatch.setenv("RECALL_AUTO_CALIBRATE", mode)
    monkeypatch.setattr(generation_cmd, "_read_manifest", lambda *_: (object(), object()))
    monkeypatch.setattr(generation_cmd, "_make_embedder", make_embedder)
    monkeypatch.setattr(generation_cmd, "load_source_policy", lambda: None)
    monkeypatch.setattr(generation_build, "build_generation", build)
    monkeypatch.setattr(_Manager, "validate", validate)
    monkeypatch.setattr(drift, "evaluate_drift", evaluate)
    monkeypatch.setattr(drift, "auto_recalibrate", recalibrate)

    _cmd_generation(_build_args("corpus.json"))
    _cmd_generation(_args("validate", generation_id="gen_built"))

    expected = [
        "embedder hashing", "build: validating", "validate: ready gen_built",
        "probe gen_built", "embedder hashing",
    ]
    if mode == "auto":
        expected.append("auto gen_built")
    assert events == expected
    assert recalibration_embedders == (probe_embedders if mode == "auto" else [])
    assert "drift measured" in capsys.readouterr().out


@pytest.mark.parametrize("failed_line", ["ready", "drift"], ids=["ready-receipt", "drift-report"])
def test_validation_recalibrates_before_writing_to_stdout(monkeypatch, failed_line: str) -> None:
    """Red proof: red_proofs.toml#generation-validation-recalibrates-before-output"""
    import sys

    import recall.drift as drift

    events: list[str] = []

    def validate(_manager: _Manager, generation_id: str) -> SimpleNamespace:
        events.append(f"ready {generation_id}")
        return SimpleNamespace(generation_id=generation_id, sources=4, chunks=17)

    def recalibrate(_repository: object, generation_id: str, _embedder: object) -> SimpleNamespace:
        events.append(f"recalibrated {generation_id}")
        return SimpleNamespace(action="carried", reason="fixture")

    class _FailingStdout:
        def write(self, text: str) -> int:
            if text.startswith(failed_line):
                raise BrokenPipeError("stdout closed")
            return len(text)

    monkeypatch.setenv("RECALL_AUTO_CALIBRATE", "auto")
    monkeypatch.setattr(_Manager, "validate", validate)
    monkeypatch.setattr(
        generation_cmd, "_make_embedder", lambda _name: SimpleNamespace(name="hashing", dim=16)
    )
    monkeypatch.setattr(
        drift, "evaluate_drift", lambda *_args, **_kwargs: SimpleNamespace(
            needs_action=True, format=lambda: "drift measured"
        )
    )
    monkeypatch.setattr(drift, "auto_recalibrate", recalibrate)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", _FailingStdout())
        with pytest.raises(BrokenPipeError, match="stdout closed"):
            _cmd_generation(_args("validate", generation_id="gen_built"))

    assert events == ["ready gen_built", "recalibrated gen_built"]


@pytest.mark.parametrize(
    ("mixed", "expected_error"),
    [(False, "manifest has no objects"), (True, "manifest mixes object schemes")],
    ids=["empty", "mixed"],
)
def test_an_s3_build_refuses_invalid_object_lists_before_building(
    monkeypatch, mixed: bool, expected_error: str,
) -> None:
    """Red proof: red_proofs.toml#generation-s3-manifest-object-preflight"""
    import hashlib

    from recall.application import generation_build
    from recall.lineage import IndexManifestV1, ManifestObjectV1
    from recall.manifest import S3ObjectReader

    objects: tuple[ManifestObjectV1, ...] = ()
    if mixed:
        objects = (
            ManifestObjectV1("s3://bucket/remote.md", "v1", "text/markdown", 1, "ab" * 32),
            ManifestObjectV1("file:///notes/local.md", "cd" * 32, "text/markdown", 1, "cd" * 32),
        )
    payload = IndexManifestV1("t-docs", "v1", objects).to_json().encode("utf-8")
    transport = SimpleNamespace(fetch=lambda _reference: SimpleNamespace(data=payload))
    effects: list[str] = []

    def make_embedder(_name: str) -> object:
        effects.append("embedder")
        return object()

    def build(*_args: object, **_kwargs: object) -> SimpleNamespace:
        effects.append("build")
        return SimpleNamespace(generation_id="gen_built", objects=0, chunks=0, reused_objects=0)

    monkeypatch.setattr(S3ObjectReader, "from_environment", classmethod(lambda cls: transport))
    monkeypatch.setattr(generation_cmd, "_make_embedder", make_embedder)
    monkeypatch.setattr(generation_cmd, "load_source_policy", lambda: None)
    monkeypatch.setattr(generation_build, "build_generation", build)
    monkeypatch.setenv("RECALL_AUTO_CALIBRATE", "off")

    error = None
    try:
        _cmd_generation(
            _build_args(
                "s3://bucket/m.json", manifest_version_id="v1",
                manifest_sha256=hashlib.sha256(payload).hexdigest(),
                manifest_size=len(payload),
            )
        )
    except ValueError as exc:
        error = str(exc)

    assert effects == []
    assert error is not None
    assert expected_error in error
