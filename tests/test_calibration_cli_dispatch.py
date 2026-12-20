"""`recall calibration` dispatches each subcommand to its repository call and prints the same lines.

Characterisation of `recall.cli_commands.calibration_cmd._cmd_calibration` for the branches no
other test drives at the CLI boundary: `carry-forward` (its report, its refusal when the inherited
threshold no longer certifies, its publication), `calibrate --publish`, `auto` in text form,
`import`, the arguments `drift` hands `evaluate_drift`, an unknown subcommand, and the conversion
of a `CalibrationError` into a one-line exit. The repository and the embedder are doubles at the
module boundary, so no database is needed. Every expected value is a literal observed on the
unsplit code at origin/master 4dddad6a8.

Red proof: red_proofs.toml#calibration-dispatch-carry-forward-default-error-bound and
red_proofs.toml#calibration-dispatch-auto-rescue-on-publish.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any

import pytest

import recall.calibration_v2 as calibration_v2
import recall.cli_commands.calibration_cmd as calibration_cmd

DSN = "postgresql://cli-double@127.0.0.1:1/none"


class _Embedder:
    name = "double"
    dim = 4


def _carried(*, certified: bool) -> SimpleNamespace:
    return SimpleNamespace(
        calibration_id="cal_carried",
        status=SimpleNamespace(value="certified" if certified else "rejected"),
        generation_id="gen_new",
        carry_forward={
            "parent_calibration_id": "cal_parent",
            "corpus_delta": 0.125,
            "sources_added": 2,
            "sources_removed": 1,
            "sources_modified": 3,
            "sources_union": 48,
            "refit_threshold": 0.47,
            "false_abstain_rate": 0.05,
            "false_confirm_rate": 0.025,
        },
        threshold=0.5,
        separability=0.93,
        separability_ci=(0.875, 0.96875),
        n_answerable=20,
        n_unanswerable=40,
        certified=certified,
        certification_reason="certified" if certified else "false confirm 30.0% over bound",
    )


class _Repository:
    """The CalibrationRepository calls `_cmd_calibration` makes, recorded in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.carried = _carried(certified=True)
        self.rescues: list[str] = []

    def calibrate(self, generation_id, labels, embedder):
        self.calls.append(("calibrate", generation_id, labels, type(embedder).__name__))
        return SimpleNamespace(
            calibration_id="cal_fit", status=SimpleNamespace(value="draft"),
            generation_id=generation_id, pipeline_fingerprint="p", corpus_fingerprint="c",
            query_set_digest="q",
        )

    def publish(self, calibration_id):
        self.calls.append(("publish", calibration_id))
        published = "gen_new" if calibration_id == "cal_carried" else "gen_fit"
        return SimpleNamespace(
            calibration_id=calibration_id, status=SimpleNamespace(value="certified"),
            generation_id=published, pipeline_fingerprint="p", corpus_fingerprint="c",
            query_set_digest="q",
        )

    def near_miss_coverage(self, _calibration_id):
        return None

    def carry_forward(self, generation_id, embedder, **kwargs):
        self.calls.append(("carry_forward", generation_id, type(embedder).__name__, kwargs))
        return self.carried

    def import_bundle(self, path, *, labels, make_embedder):
        self.calls.append(("import_bundle", path, labels, callable(make_embedder)))
        return "imported cal_imported"


@pytest.fixture
def repository(monkeypatch) -> _Repository:
    double = _Repository()
    monkeypatch.setattr(calibration_v2, "CalibrationRepository", lambda *a, **k: double)
    monkeypatch.setattr(calibration_v2, "load_query_set", lambda path: ([f"labels:{path}"], "d"))
    monkeypatch.setattr(calibration_cmd, "_make_embedder", lambda _name: _Embedder())
    monkeypatch.setattr(
        calibration_cmd, "_rescue_after_publish",
        lambda _args, generation_id, _make_embedder: double.rescues.append(generation_id),
    )
    return double


def _args(command: str, **extra: Any) -> argparse.Namespace:
    base = {"dsn": DSN, "tenant": "t", "calibration_cmd": command, "embedder": "double"}
    return argparse.Namespace(**{**base, **extra})


def _carry_args(**extra: Any) -> argparse.Namespace:
    values = {"generation": "gen_new", "parent_calibration_id": None, "max_corpus_delta": None,
              "max_error": None, "publish": False}
    return _args("carry-forward", **{**values, **extra})


CARRY_REPORT = [
    "calibration: cal_carried",
    "status: certified",
    "generation: gen_new",
    "carried forward from: cal_parent",
    "corpus delta: 0.1250 (+2 -1 ~3 of 48 sources, bound 0.25)",
    "inherited threshold: 0.5",
    "a refit here would have chosen: 0.47",
    "separability on this generation: 0.9300 CI [0.8750, 0.9688] over 20 answerable / "
    "40 unanswerable",
    "at the inherited threshold: false abstain 5.0% of 20, false confirm 2.5% of 40 (bound 10.0%)",
]


def test_carry_forward_reports_the_inherited_threshold_under_the_default_bounds(
    repository, capsys
) -> None:
    calibration_cmd._cmd_calibration(_carry_args())
    assert capsys.readouterr().out.splitlines() == CARRY_REPORT
    assert repository.calls == [(
        "carry_forward", "gen_new", "_Embedder",
        {"parent_calibration_id": None, "max_corpus_delta": 0.25, "max_error": 0.1},
    )], "carry-forward did not apply the default corpus delta and error bounds"
    assert repository.rescues == []


def test_carry_forward_passes_explicit_bounds_and_publishes(repository, capsys) -> None:
    calibration_cmd._cmd_calibration(_carry_args(
        parent_calibration_id="cal_parent", max_corpus_delta=0.5, max_error=0.2, publish=True,
    ))
    lines = capsys.readouterr().out.splitlines()
    assert lines[4] == "corpus delta: 0.1250 (+2 -1 ~3 of 48 sources, bound 0.5)"
    assert lines[8].endswith("(bound 20.0%)")
    assert lines[9:] == ["published: cal_carried"]
    assert repository.calls == [
        ("carry_forward", "gen_new", "_Embedder",
         {"parent_calibration_id": "cal_parent", "max_corpus_delta": 0.5, "max_error": 0.2}),
        ("publish", "cal_carried"),
    ]
    assert repository.rescues == ["gen_new"]


def test_carry_forward_rebuilds_rescue_when_publication_output_fails(repository, monkeypatch) -> None:
    """Red proof: red_proofs.toml#calibration-carry-forward-rescue-before-output."""

    def write(*_args: Any, **_kwargs: Any) -> None:
        if repository.calls[-1] == ("publish", "cal_carried"):
            raise BrokenPipeError("stdout closed")

    monkeypatch.setattr(calibration_cmd, "print", write, raising=False)
    with pytest.raises(BrokenPipeError, match="stdout closed"):
        calibration_cmd._cmd_calibration(_carry_args(publish=True))
    assert repository.rescues == ["gen_new"]


def test_carry_forward_that_no_longer_certifies_exits_without_publishing(
    repository, capsys
) -> None:
    repository.carried = _carried(certified=False)
    with pytest.raises(SystemExit) as caught:
        calibration_cmd._cmd_calibration(_carry_args(publish=True))
    assert str(caught.value) == (
        "the inherited threshold no longer certifies on this generation; the evidence is "
        "retained as a rejected artifact. Recalibrate with `recall calibration calibrate`."
    )
    out = capsys.readouterr().out.splitlines()
    assert out[1] == "status: rejected"
    assert out[-1] == "NOT certified: false confirm 30.0% over bound"
    assert [call[0] for call in repository.calls] == ["carry_forward"]
    assert repository.rescues == []


def test_calibrate_with_publish_publishes_then_rebuilds_the_rescue(repository, capsys) -> None:
    calibration_cmd._cmd_calibration(
        _args("calibrate", generation="gen_fit", query_file="q.json", publish=True)
    )
    assert capsys.readouterr().out.splitlines()[:6] == [
        "calibration: cal_fit",
        "status: certified",
        "generation: gen_fit",
        "pipeline: p",
        "corpus: c",
        "queries: q",
    ]
    assert repository.calls == [
        ("calibrate", "gen_fit", ["labels:q.json"], "_Embedder"),
        ("publish", "cal_fit"),
    ]
    assert repository.rescues == ["gen_fit"]



@pytest.mark.parametrize("command", ["calibrate", "carry-forward", "auto"])
def test_calibration_publication_reuses_the_scoring_embedder(monkeypatch, command) -> None:
    """Red proof: red_proofs.toml#calibration-publish-reuses-scoring-embedder."""
    import recall.drift as drift
    from recall.application import generation_artifacts as generation_rescue
    from recall.cli_commands import _shared

    repository = _Repository()
    constructed: list[_Embedder] = []
    scored: list[_Embedder] = []
    upkeep: list[_Embedder] = []

    def construct(_name):
        embedder = _Embedder()
        constructed.append(embedder)
        return embedder

    def calibrate(generation_id, labels, embedder):
        scored.append(embedder)
        return _Repository.calibrate(repository, generation_id, labels, embedder)

    def carry_forward(generation_id, embedder, **kwargs):
        scored.append(embedder)
        return _Repository.carry_forward(repository, generation_id, embedder, **kwargs)

    def rebuild(_dsn, _tenant, _generation_id, factory):
        upkeep.extend((factory(), factory()))
        return ""

    monkeypatch.setattr(calibration_v2, "CalibrationRepository", lambda *_a, **_kw: repository)
    monkeypatch.setattr(calibration_v2, "load_query_set", lambda _path: ([], "labels"))
    monkeypatch.setattr(calibration_cmd, "_make_embedder", construct)
    monkeypatch.setattr(_shared, "_make_embedder", construct)
    monkeypatch.setattr(repository, "calibrate", calibrate)
    monkeypatch.setattr(repository, "carry_forward", carry_forward)
    monkeypatch.setattr(generation_rescue, "after_publish", rebuild)
    monkeypatch.setattr(drift, "_published_calibration", lambda _repo: SimpleNamespace(
        calibration_id="cal_parent", generation_id="gen_parent", threshold=0.5,
    ))

    if command == "carry-forward":
        args = _carry_args(publish=True)
    else:
        args = _args(command, generation="gen_new", query_file="labels.json", publish=True, json=False)
    calibration_cmd._cmd_calibration(args)

    assert len(constructed) == 1, "scoring and publication upkeep constructed separate embedders"
    assert scored == constructed
    assert upkeep == constructed * 2


@pytest.mark.parametrize("same_generation", [False, True], ids=["no-parent", "already-bound"])
def test_calibration_auto_skips_without_loading_an_embedder(repository, monkeypatch, capsys, same_generation) -> None:
    """Red proof: red_proofs.toml#calibration-auto-skips-before-loading-embedder."""
    import recall.drift as drift

    calls: list[str] = []

    def construct(name):
        calls.append(name)
        return _Embedder()

    parent = SimpleNamespace(calibration_id="cal_current", generation_id="gen_current") if same_generation else None
    monkeypatch.setattr(drift, "_published_calibration", lambda _repo: parent)
    monkeypatch.setattr(drift, "_superseded_on", lambda *_args: None)
    monkeypatch.setattr(calibration_cmd, "_make_embedder", construct)

    calibration_cmd._cmd_calibration(_args("auto", generation="gen_current", publish=True, json=False))

    assert "action: skipped" in capsys.readouterr().out
    assert calls == [], "a no-op calibration constructed an embedder"
    assert not repository.calls
    assert not repository.rescues


def test_import_without_labels_passes_none_and_prints_the_result(repository, capsys) -> None:
    calibration_cmd._cmd_calibration(_args("import", path="bundle.json", labels_file=None))
    assert capsys.readouterr().out == "imported cal_imported\n"
    assert repository.calls == [("import_bundle", "bundle.json", None, True)]


def test_import_with_labels_passes_the_loaded_set(repository, capsys) -> None:
    calibration_cmd._cmd_calibration(_args("import", path="bundle.json", labels_file="l.json"))
    assert repository.calls == [("import_bundle", "bundle.json", ["labels:l.json"], True)]


@pytest.mark.parametrize(
    ("action", "published", "exit_code", "rescued"),
    [("carried", True, None, ["gen_auto"]), ("failed", False, 1, []), ("skipped", False, None, [])],
    ids=["carried", "failed", "skipped"],
)
def test_auto_prints_its_outcome_as_text(
    repository, monkeypatch, capsys, action, published, exit_code, rescued
) -> None:
    import recall.drift as drift

    seen: list[tuple[Any, ...]] = []

    def auto_recalibrate(repo, generation_id, embedder, *, publish):
        seen.append((repo is repository, generation_id, callable(embedder), publish))
        return SimpleNamespace(
            action=action, calibration_id="cal_auto" if published else None,
            published=published, reason=f"{action} reason",
        )

    monkeypatch.setattr(drift, "auto_recalibrate", auto_recalibrate)
    args = _args("auto", generation="gen_auto", publish=True, json=False)
    if exit_code is None:
        calibration_cmd._cmd_calibration(args)
    else:
        with pytest.raises(SystemExit) as caught:
            calibration_cmd._cmd_calibration(args)
        assert caught.value.code == exit_code
    assert capsys.readouterr().out.splitlines() == [
        f"action: {action}",
        f"calibration: {'cal_auto' if published else 'none'}",
        f"published: {'yes' if published else 'no'}",
        f"reason: {action} reason",
    ]
    assert seen == [(True, "gen_auto", True, True)]
    assert repository.rescues == rescued, "auto did not rebuild the rescue exactly when it published"


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_auto_rebuilds_rescue_when_publication_output_fails(repository, monkeypatch, as_json) -> None:
    """Red proof: red_proofs.toml#calibration-auto-rescue-before-output."""
    import recall.drift as drift

    def auto_recalibrate(repo, generation_id, _embedder, *, publish):
        assert publish
        repo.publish("cal_auto")
        return SimpleNamespace(
            action="carried", calibration_id="cal_auto", published=True, reason="carried",
            to_dict=lambda: {"published": True, "generation_id": generation_id},
        )

    def write(*_args: Any, **_kwargs: Any) -> None:
        assert repository.calls == [("publish", "cal_auto")]
        raise BrokenPipeError("stdout closed")

    monkeypatch.setattr(drift, "auto_recalibrate", auto_recalibrate)
    monkeypatch.setattr(calibration_cmd, "print", write, raising=False)
    with pytest.raises(BrokenPipeError, match="stdout closed"):
        calibration_cmd._cmd_calibration(_args("auto", generation="gen_auto", publish=True, json=as_json))
    assert repository.rescues == ["gen_auto"]


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            {"generation": "gen_d", "path": None, "probe": True, "screen_delta": None},
            {"generation_id": "gen_d", "corpus_objects": None, "candidate_label": "gen_d",
             "embedder": "factory", "screen_delta": 0.05, "probe": True},
        ),
        (
            {"generation": "gen_d", "path": None, "probe": False, "screen_delta": 0.2},
            {"generation_id": "gen_d", "corpus_objects": None, "candidate_label": "gen_d",
             "embedder": None, "screen_delta": 0.2, "probe": False},
        ),
        (
            {"generation": None, "path": "corpus", "probe": True, "screen_delta": None, "glob": "*.md"},
            {"generation_id": None, "corpus_objects": ["objects:corpus:*.md"],
             "candidate_label": "corpus", "embedder": None, "screen_delta": 0.05, "probe": True},
        ),
        (
            {"generation": None, "path": "corpus", "probe": True, "screen_delta": None},
            {"generation_id": None, "corpus_objects": ["objects:corpus:None"],
             "candidate_label": "corpus", "embedder": None, "screen_delta": 0.05, "probe": True},
        ),
    ],
)
def test_drift_hands_evaluate_drift_its_candidate_and_a_lazy_embedder(
    repository, monkeypatch, capsys, extra, expected
) -> None:
    import recall.drift as drift

    seen: list[dict[str, Any]] = []

    def evaluate_drift(repo, **kwargs):
        assert repo is repository
        factory = kwargs["embedder"]
        kwargs["embedder"] = None if factory is None else "factory"
        if factory is not None:
            assert isinstance(factory(), _Embedder)
        seen.append(kwargs)
        return SimpleNamespace(
            to_dict=lambda: {"verdict": "stable"}, format=lambda: "drift: stable",
            needs_action=True,
        )

    monkeypatch.setattr(drift, "evaluate_drift", evaluate_drift)
    monkeypatch.setattr(
        drift, "corpus_objects_for_directory", lambda path, glob: [f"objects:{path}:{glob}"]
    )
    calibration_cmd._cmd_calibration(
        _args("drift", **{"glob": None, "json": False, "strict": False, **extra})
    )
    assert capsys.readouterr().out == "drift: stable\n"
    assert seen == [expected]


@pytest.mark.parametrize("pattern", ["*.txt", "**/*.md"], ids=["custom", "default"])
def test_cli_drift_refuses_explicit_glob_without_path(repository, monkeypatch, pattern) -> None:
    """Red proof: red_proofs.toml#calibration-drift-rejects-generation-glob."""
    import recall.drift as drift
    from recall.cli import main

    def evaluate(*_args, **_kwargs):
        raise AssertionError("the ignored --glob reached drift evaluation")

    monkeypatch.setattr(drift, "evaluate_drift", evaluate)
    refusal = None
    try:
        main(["--serving-dsn", DSN, "calibration", "drift", "--generation", "gen_d", "--glob", pattern])
    except SystemExit as exc:
        refusal = str(exc)
    assert refusal is not None, "drift accepted a glob without a path"
    assert "--glob requires --path" in refusal


def test_drift_json_and_strict(repository, monkeypatch, capsys) -> None:
    import recall.drift as drift

    monkeypatch.setattr(drift, "evaluate_drift", lambda _repo, **_kw: SimpleNamespace(
        to_dict=lambda: {"verdict": "required"}, format=lambda: "text", needs_action=True,
    ))
    with pytest.raises(SystemExit) as caught:
        calibration_cmd._cmd_calibration(_args(
            "drift", generation="g", path=None, glob=None, probe=False, screen_delta=None,
            json=True, strict=True,
        ))
    assert caught.value.code == 1
    assert capsys.readouterr().out == '{\n  "verdict": "required"\n}\n'


def test_an_unknown_subcommand_is_refused_by_name(repository) -> None:
    with pytest.raises(SystemExit) as caught:
        calibration_cmd._cmd_calibration(_args("bogus"))
    assert str(caught.value) == "unknown calibration subcommand: bogus"


def test_a_calibration_error_exits_with_its_message(repository, monkeypatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise calibration_v2.CalibrationError("bundle refused: digest mismatch")

    monkeypatch.setattr(repository, "import_bundle", refuse)
    with pytest.raises(SystemExit) as caught:
        calibration_cmd._cmd_calibration(_args("import", path="b.json", labels_file=None))
    assert str(caught.value) == "bundle refused: digest mismatch"
    assert isinstance(caught.value.__cause__, calibration_v2.CalibrationError)
