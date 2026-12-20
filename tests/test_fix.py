"""`recall lint --fix`: propose the frontmatter edge a memo already states in prose.

The dangerous part is DIRECTION. The schema has no `superseded_by`, so "A is superseded by B"
must be written as `supersedes: A` on **B**. Getting it backwards would declare the live memo
stale and demote it beneath the one it replaced — the exact failure the trust layer exists to
prevent, caused by the tool meant to fix it. Hence a pure, string-only test for the rule.

The second rule is refusal: a fix is proposed only when the named target resolves to exactly one
file. A bare "DEPRECATED" with no target is reported, never guessed.
"""
from __future__ import annotations

import os

import pytest

from recall.cli import main
from recall.fix import (
    PROPOSAL_ID_HEX_DIGITS,
    Proposal,
    SupersessionCycle,
    UnreadableMemo,
    apply_proposal,
    extract_edges,
    propose_fixes,
)
from recall.frontmatter import encodable_name, parse_frontmatter


def _write(d, name, text):
    (d / name).write_text(text, encoding="utf-8")


# --- direction, on strings alone --------------------------------------------------------------


def test_active_voice_means_this_memo_supersedes_the_target():
    active, passive = extract_edges("This decision supersedes [[old_plan_2026-01-01]].")
    assert active == ["old_plan_2026-01-01"]
    assert passive == []


def test_passive_voice_means_the_target_supersedes_this_memo():
    active, passive = extract_edges("Superseded by [[new_plan_2026-02-02]] after the review.")
    assert passive == ["new_plan_2026-02-02"]
    assert active == []


def test_replaced_by_is_passive_and_replaces_is_active():
    assert extract_edges("replaced by [[b_memo_x]]")[1] == ["b_memo_x"]
    assert extract_edges("replaces [[a_memo_x]]")[0] == ["a_memo_x"]


def test_reference_forms_are_all_recognised():
    for ref in ("[[old_plan_2026-01-01]]", "[old_plan_2026-01-01]",
                "`old_plan_2026-01-01`", "old_plan_2026-01-01.md", "old_plan_2026-01-01"):
        active, _ = extract_edges(f"This supersedes {ref}.")
        assert active, f"did not recognise {ref!r}"


def test_a_marker_with_no_target_yields_nothing():
    """A bare closure marker is exactly the case that must NOT be guessed at."""
    assert extract_edges("This approach is DEPRECATED and no longer used.") == ([], [])


# --- proposals against a corpus ---------------------------------------------------------------


def test_passive_marker_writes_the_edge_on_the_other_file(tmp_path):
    _write(tmp_path, "old.md", "# old\n\nSuperseded by [[new_decision_2026]].")
    _write(tmp_path, "new_decision_2026.md", "# new\n\nthe current decision")
    proposals, _ = propose_fixes(tmp_path)
    assert len(proposals) == 1
    p = proposals[0]
    assert p.edit_file == "new_decision_2026.md", "edge must go on the SUCCESSOR"
    assert p.target == "old.md"


def test_active_marker_writes_the_edge_on_this_file(tmp_path):
    _write(tmp_path, "old_thing_2026.md", "# old\n\nthe original")
    _write(tmp_path, "new.md", "# new\n\nThis supersedes [[old_thing_2026]].")
    proposals, _ = propose_fixes(tmp_path)
    assert len(proposals) == 1
    assert proposals[0].edit_file == "new.md"
    assert proposals[0].target == "old_thing_2026"


def test_an_unresolvable_target_is_reported_not_guessed(tmp_path):
    _write(tmp_path, "a.md", "# a\n\nSuperseded by [[something_never_written]].")
    proposals, unfixable = propose_fixes(tmp_path)
    assert proposals == []
    assert unfixable and "not a file in the corpus" in unfixable[0].reason


def test_proposals_ignore_directories_matching_the_corpus_glob(tmp_path):
    """red_proofs.toml#corpus-glob-directories-are-not-memos"""
    (tmp_path / "draft_plan_2026.md").mkdir()
    _write(tmp_path, "real_plan_2026.md", "# The original plan")
    _write(tmp_path, "new.md", "This supersedes [[draft_plan_2026]].")
    _write(tmp_path, "replacement.md", "This supersedes [[real_plan_2026]].")

    proposals, unfixable = propose_fixes(tmp_path)

    assert [proposal.edit_file for proposal in proposals] == ["replacement.md"]
    assert len(unfixable) == 1
    assert "not a file in the corpus" in unfixable[0].reason


def test_an_ambiguous_target_is_reported_not_guessed(tmp_path):
    for sub in ("x", "y"):
        (tmp_path / sub).mkdir()
        _write(tmp_path / sub, "dup_memo_2026.md", "# dup\n\nbody")
    _write(tmp_path, "new.md", "# new\n\nThis supersedes [[dup_memo_2026]].")
    proposals, unfixable = propose_fixes(tmp_path)
    assert proposals == []
    assert unfixable and "matches 2 files" in unfixable[0].reason


def test_an_existing_edge_is_never_overwritten(tmp_path):
    """A memo that declares one edge takes a second beside it; the first is never lost."""
    _write(tmp_path, "old_thing_2026.md", "# old\n\nbody")
    _write(tmp_path, "other_thing_2026.md", "# other\n\nbody")
    _write(tmp_path, "new.md",
           "---\nsupersedes: other_thing_2026.md\n---\n# new\n\nThis supersedes [[old_thing_2026]].")
    proposals, unfixable = propose_fixes(tmp_path)
    assert [p.edit_file for p in proposals] == ["new.md"] and unfixable == []
    apply_proposal(tmp_path, proposals[0])
    meta, _ = parse_frontmatter((tmp_path / "new.md").read_text(encoding="utf-8"))
    assert meta["supersedes"] == ["other_thing_2026.md", "old_thing_2026"]


def test_a_memo_that_already_declares_the_edge_produces_no_proposal(tmp_path):
    _write(tmp_path, "old_thing_2026.md", "# old\n\nbody")
    _write(tmp_path, "new.md",
           "---\nsupersedes: old_thing_2026\n---\n# new\n\nThis supersedes [[old_thing_2026]].")
    proposals, _ = propose_fixes(tmp_path)
    assert proposals == []


# --- writing ----------------------------------------------------------------------------------


def test_apply_adds_frontmatter_to_a_file_without_any(tmp_path):
    _write(tmp_path, "old_thing_2026.md", "# old\n\nbody")
    _write(tmp_path, "new.md", "# new\n\nThis supersedes [[old_thing_2026]].")
    proposals, _ = propose_fixes(tmp_path)
    apply_proposal(tmp_path, proposals[0])

    meta, body = parse_frontmatter((tmp_path / "new.md").read_text(encoding="utf-8"))
    assert meta["supersedes"] == "old_thing_2026"
    assert body.startswith("# new"), "the body must survive untouched"


def test_apply_preserves_existing_frontmatter_keys_and_body(tmp_path):
    _write(tmp_path, "old_thing_2026.md", "# old\n\nbody")
    _write(tmp_path, "new.md",
           "---\nvalid_until: 2030-01-01\n---\n# new\n\nThis supersedes [[old_thing_2026]].\n\ntail")
    proposals, _ = propose_fixes(tmp_path)
    apply_proposal(tmp_path, proposals[0])

    text = (tmp_path / "new.md").read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)
    assert meta["valid_until"] == "2030-01-01"
    assert meta["supersedes"] == "old_thing_2026"
    assert body.rstrip().endswith("tail")


def test_apply_prepends_a_block_rather_than_writing_into_prose(tmp_path):
    """A leading ``---`` is a horizontal rule, not an open frontmatter block.

    Scanning forward for the next ``---`` put ``supersedes:`` in the middle of the author's own
    prose. This is the one path in the package that rewrites a user's memo in place, so the
    damage was on disk: the inserted key then DID parse as frontmatter, and the whole first
    section dropped out of retrieval as a side effect of a lint fix.
    """
    _write(tmp_path, "old_thing_2026.md", "# old\n\nbody")
    prose = "---\n\n# new\n\nThis supersedes [[old_thing_2026]].\n\n---\n\nContact ops.\n"
    _write(tmp_path, "new.md", prose)
    proposals, _ = propose_fixes(tmp_path)
    apply_proposal(tmp_path, proposals[0])

    text = (tmp_path / "new.md").read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)
    assert meta["supersedes"] == "old_thing_2026"
    assert body == prose, "the author's document survives byte for byte, opening rule included"


def test_applying_makes_the_edge_real_end_to_end(tmp_path):
    """The point of the feature: after the fix, the corpus lints clean and the edge exists."""
    from recall.lint import lint_corpus
    from recall.store import resolve_supersession

    _write(tmp_path, "old.md", "# old\n\nSuperseded by [[new_decision_2026]].")
    _write(tmp_path, "new_decision_2026.md", "# new\n\nthe current decision")
    assert any(i.code == "closure-marker-unlinked" for i in lint_corpus(tmp_path))

    proposals, _ = propose_fixes(tmp_path)
    for p in proposals:
        apply_proposal(tmp_path, p)

    assert not any(i.code == "closure-marker-unlinked" for i in lint_corpus(tmp_path))
    rows = []
    for f in sorted(tmp_path.glob("*.md")):
        meta, _ = parse_frontmatter(f.read_text(encoding="utf-8"))
        rows.append((f.name, meta.get("supersedes")))
    edges, unresolved = resolve_supersession(rows)
    assert edges == {"old.md": "new_decision_2026.md"}
    assert unresolved == frozenset()


# --- rejecting what real memos are actually full of --------------------------------------------


def test_markdown_checkboxes_are_not_document_references():
    """`[x]` and `[ ]` are everywhere in real notes; a single-bracket pattern matched them."""
    assert extract_edges("- [x] superseded by the new plan\n- [ ] replaces nothing")[0] == []
    assert extract_edges("- [x] superseded by the new plan")[1] == []


def test_inline_code_is_not_a_document_reference():
    """Backticks mean code in these memos. One real match captured
    `curate_wallets.wallet_weight = clamp(...)` as a filename."""
    body = "This supersedes `curate_wallets.wallet_weight = clamp(shrunk_EV/REF_EV)` behaviour."
    assert extract_edges(body) == ([], [])


def test_a_long_prose_aside_is_not_a_document_reference():
    """A real bracket match ran 600 characters into the next paragraph."""
    body = "superseded by [a long editorial aside that rambles on " + "and on " * 40 + "]"
    assert extract_edges(body)[1] == []


def test_a_bare_stem_needs_a_year_to_count():
    """Without a date a bare token is indistinguishable from ordinary prose."""
    assert extract_edges("This supersedes the old_rate_policy entirely.")[0] == []
    assert extract_edges("This supersedes old_rate_policy_2026-03-01.")[0] == \
        ["old_rate_policy_2026-03-01"]


def test_an_index_file_never_proposes_an_edge(tmp_path):
    """An index ENUMERATES closed decisions; it does not supersede them.

    On the real corpus, `closed_hypotheses_index.md` listing an archived memo was read as
    "the archive supersedes the index" — syntactically valid, semantically backwards.
    """
    _write(tmp_path, "old_thing_2026-01-01.md", "# old\n\nbody")
    _write(tmp_path, "closed_hypotheses_index.md",
           "# closed\n\n- replaces old_thing_2026-01-01")
    proposals, _ = propose_fixes(tmp_path)
    assert proposals == []


# --- refusals learned from reviewing real proposals --------------------------------------------
#
# Reviewing 4 proposals against the real corpus: 1 correct, 2 partial, 1 flat wrong. Each
# sentence below keeps the exact grammatical shape of the memo sentence that produced the bad
# proposal; the nouns are synthetic, because the originals came from a private corpus.


def test_reported_speech_is_refused():
    """The subject of "supersedes" is ANOTHER document, so the sentence reports a relation
    rather than declaring this memo's own.

    Same shape as a real deployment memo's sentence. Attributing this to the
    narrating memo invented a second, false claimant for an edge that another memo already
    declares correctly — the worst kind of false positive, because it looks authoritative.
    """
    body = ("First annotations: cache closure memo supersedes "
            "`project_cache_warmup_2026-06-24`; eviction-order falsified")
    assert extract_edges(body) == ([], [])


def test_superseding_a_claim_inside_a_document_is_refused():
    """Same shape as a real memo's sentence.

    It supersedes one CLAIM in the predecessor, not the predecessor. Declaring `supersedes:`
    would demote the whole document and lose everything else it holds.
    """
    body = ('Live HOLD, gate #1387 (06-13). Supersedes the *inferred* "cold start" claim in '
            "[[project_cache_vs_disk_latency_2026-06-08]] with **direct trace proof**.")
    assert extract_edges(body) == ([], [])


def test_superseding_the_scope_of_a_document_is_refused():
    """Same shape as a real drift-reconcile memo's sentence."""
    body = ("md5 census on 2026-06-16 shows most flagged files now MATCH master. "
            "Supersedes the scope in [[project_host_manual_drift_subsystems_2026-06-15]].")
    assert extract_edges(body) == ([], [])


def test_the_last_surviving_proposal_was_also_wrong():
    """This test previously asserted the OPPOSITE, and that assertion was mine, not the author's.

    Same shape as a real CI-pipeline memo's sentence. I judged it the one genuine
    edge of four and wrote a test pinning that it must survive the refusals. Asked directly, the
    author said it **augments** — the hedge in "Supersedes/augments" was the answer all along.
    A test encoding a reviewer's guess is worth less than one question to whoever wrote the memo.

    Final tally on the real corpus: 60 prose closure markers, **zero** safely auto-declarable.
    """
    body = "Supersedes/augments [[feedback_ci_green_constraints_2026-06-22]]."
    assert extract_edges(body) == ([], [])


def test_an_ordinary_subject_is_not_mistaken_for_reported_speech():
    """"This decision supersedes X" is the memo's own claim — the refusal must not overreach."""
    assert extract_edges("This decision supersedes [[old_plan_2026-01-01]].")[0] == \
        ["old_plan_2026-01-01"]


def test_a_hedged_marker_is_refused():
    """Same shape as a real CI-pipeline memo's sentence, the last surviving
    proposal, and the author's answer when asked was **augments**.

    The slash was doing real work. An augmenting memo does not replace its predecessor, and
    declaring the edge would demote a memo that is still current. A hedge is the author saying
    they are not sure; resolving it for them is the confident wrong answer this project exists
    to avoid.
    """
    body = "Supersedes/augments [[feedback_ci_green_constraints_2026-06-22]]."
    assert extract_edges(body) == ([], [])


def test_other_hedges_are_refused_too():
    for body in (
        "This partially supersedes [[old_plan_2026-01-01]].",
        "Largely supersedes [[old_plan_2026-01-01]].",
        "Supersedes or augments [[old_plan_2026-01-01]].",
    ):
        assert extract_edges(body) == ([], []), body


def test_an_unhedged_claim_is_still_accepted():
    """The refusals must not swallow a plain, committed statement."""
    assert extract_edges("This decision supersedes [[old_plan_2026-01-01]].")[0] == \
        ["old_plan_2026-01-01"]
    assert extract_edges("Superseded by [[new_plan_2026-02-02]].")[1] == ["new_plan_2026-02-02"]


def test_apply_proposal_preserves_the_memo_when_the_write_fails(tmp_path, monkeypatch):
    """A crash / disk-full mid-write must not corrupt the user's memo (DAT-001).

    ``apply_proposal`` is the one path in the package that rewrites a user's own document in
    place. The pre-fix code used ``Path.write_text``, which opens mode ``'w'`` and truncates the
    file to zero bytes *before* the first byte of new content is written — there is no staging
    step, so an interruption commits corruption and nothing can roll it back. The fix stages the
    new content in a sibling temp file and swaps it in with a single ``os.replace``; if that
    rename fails, the original is left untouched.

    Injecting a failure at ``os.replace`` therefore separates the two: the fixed code raises and
    leaves the memo byte-for-byte intact, while the pre-fix code has no ``os.replace`` in its
    path at all — it writes in place and returns success, so this test's ``pytest.raises`` fails
    with *DID NOT RAISE*. That absence of an atomic stage is exactly the defect.
    """
    memo = tmp_path / "note.md"
    original = "---\ntitle: keep me\n---\n\nprecious body\n"
    memo.write_text(original, encoding="utf-8")
    proposal = Proposal(
        edit_file="note.md",
        target="new_decision_2026",
        evidence_file="other.md",
        evidence="This supersedes [[note]].",
    )

    real_replace = os.replace

    def failing_replace(src, dst, *a, **k):
        if os.fspath(dst).replace("\\", "/").endswith("/note.md"):
            raise OSError(28, "simulated ENOSPC on atomic rename")  # errno 28 == ENOSPC
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError):
        apply_proposal(tmp_path, proposal)

    # The original memo must survive the failed write byte-for-byte, and no temp litter is left.
    assert memo.read_text(encoding="utf-8") == original
    assert set(tmp_path.iterdir()) == {memo, tmp_path / ".recall"}, "no partial temp file should be left behind"


@pytest.mark.skipif(not hasattr(os, "pathconf"), reason="requires the filesystem name limit")
def test_apply_proposal_supports_a_memo_at_the_filename_limit(tmp_path):
    """Cites red_proofs.toml#atomic-write-bounds-staging-name."""
    name_limit = os.pathconf(tmp_path, "PC_NAME_MAX")
    memo = tmp_path / ("n" * (name_limit - len(".md")) + ".md")
    memo.write_bytes(b"# Original memo\n")
    proposal = Proposal(memo.name, "new_decision", "other.md", "An explicit replacement.")

    error = None
    try:
        apply_proposal(tmp_path, proposal)
    except OSError as exc:
        error = exc

    assert error is None
    assert b"supersedes: new_decision" in memo.read_bytes()


@pytest.mark.parametrize("private", [False, True])
def test_atomic_replacement_refuses_hard_linked_targets(tmp_path, private):
    """Cites red_proofs.toml#atomic-write-preserves-hard-link-aliases."""
    from recall.atomic_write import atomic_write_bytes

    memo = tmp_path / "memo.md"
    alias = tmp_path / "alias.md"
    memo.write_bytes(b"original memo\n")
    try:
        os.link(memo, alias)
    except OSError as exc:
        pytest.skip(f"Hard links are unavailable: {exc}")

    with pytest.raises(OSError, match="multiple hard links"):
        atomic_write_bytes(memo, b"revised memo\n", private=private)

    assert memo.read_bytes() == alias.read_bytes() == b"original memo\n"
    assert memo.samefile(alias)
    assert set(tmp_path.iterdir()) == {memo, alias}


def test_atomic_replacement_keeps_the_stage_short_for_a_short_target(tmp_path, monkeypatch):
    """Cites red_proofs.toml#atomic-write-keeps-short-staging-paths."""
    from recall import atomic_write

    path = tmp_path / "a"
    path.write_bytes(b"old")
    mkstemp = atomic_write.tempfile.mkstemp

    def stage(*, dir, prefix, suffix):
        assert len(prefix) <= len(f".{path.name}."), "a short target needs more directory path space"
        return mkstemp(dir=dir, prefix=prefix, suffix=suffix)

    monkeypatch.setattr(atomic_write.tempfile, "mkstemp", stage)
    atomic_write.atomic_write_bytes(path, b"new")
    assert path.read_bytes() == b"new"


def test_atomic_write_stages_away_from_a_missing_hidden_output(tmp_path, monkeypatch):
    """Cites red_proofs.toml#atomic-write-keeps-stage-separate-from-destination."""
    from recall import atomic_write

    mkstemp = atomic_write.tempfile.mkstemp
    for name in (".0destination.tmp", ".1destination.tmp"):
        path = tmp_path / name

        def stage(*, dir, prefix, suffix):
            assert not name.startswith(prefix)
            assert not path.exists()
            return mkstemp(dir=dir, prefix=prefix, suffix=suffix)

        with monkeypatch.context() as patch:
            patch.setattr(atomic_write.tempfile, "mkstemp", stage)
            atomic_write.atomic_write_bytes(path, b"new")
        assert path.read_bytes() == b"new"


# --- bytes, not text --------------------------------------------------------------------------
#
# Every assertion above reads back through `read_text`, whose universal-newline decoding and
# `utf-8` codec hide exactly the two defects below: a memo can lose its BOM and have every line
# ending rewritten and still compare equal. These read `read_bytes`.


def _write_bytes(d, name, raw):
    (d / name).write_bytes(raw)


def test_apply_proposal_preserves_a_utf8_bom(tmp_path):
    """`parse_frontmatter` tolerates a leading BOM precisely because Windows editors add one.

    Reading `utf-8-sig` (which strips it) and writing `utf-8` (which does not put it back) means
    declaring an edge silently re-encodes the user's memo. Nothing warns, and the next time they
    open it their editor sees a different file than the one it wrote.
    """
    _write_bytes(tmp_path, "old_thing_2026.md", b"# old\n\nbody\n")
    original = "\ufeff# new\n\nThis supersedes [[old_thing_2026]].\n".encode("utf-8")
    _write_bytes(tmp_path, "new.md", original)

    proposals, _ = propose_fixes(tmp_path)
    apply_proposal(tmp_path, proposals[0])

    raw = (tmp_path / "new.md").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "the BOM was eaten"
    assert raw.count(b"\xef\xbb\xbf") == 1, "the BOM was duplicated"
    meta, _ = parse_frontmatter(raw.decode("utf-8-sig"))
    assert meta["supersedes"] == "old_thing_2026"


def test_a_created_frontmatter_block_uses_the_memos_own_line_endings(tmp_path):
    """The other branch, and the common one for `lint --fix`: a memo with no block yet.

    The insert-into-an-existing-block path borrows the closing fence's terminator, so it is CRLF
    safe almost by accident. The path that CREATES a block writes three lines of its own, and
    nothing forces those to match the file unless it is asked to — a CRLF memo would open with
    three LF-only lines above prose that is CRLF throughout.
    """
    _write_bytes(tmp_path, "old_thing_2026.md", b"# old\r\n\r\nbody\r\n")
    original = b"# new\r\n\r\nThis supersedes [[old_thing_2026]].\r\n"
    _write_bytes(tmp_path, "new.md", original)

    proposals, _ = propose_fixes(tmp_path)
    apply_proposal(tmp_path, proposals[0])

    raw = (tmp_path / "new.md").read_bytes()
    assert raw.replace(b"\r\n", b"").count(b"\n") == 0, "a lone LF was introduced"
    assert raw.count(b"\r\n") == original.count(b"\r\n") + 3, "the opened block is not CRLF"
    assert raw.endswith(original), "the prose must be untouched"


def test_apply_proposal_preserves_crlf_line_endings(tmp_path):
    """Splitting and rejoining on `"\n"` normalises every line ending in the file.

    The visible damage is one LF-only line inside a CRLF memo, which is invisible in an editor and
    present in every diff; the full damage is that the whole file is rewritten. The count is
    asserted both ways: no lone LF anywhere, and exactly the original CRLFs plus the line added.
    """
    _write_bytes(tmp_path, "old_thing_2026.md", b"# old\r\n\r\nbody\r\n")
    original = b"---\r\nvalid_until: 2030-01-01\r\n---\r\n# new\r\n\r\nThis supersedes [[old_thing_2026]].\r\n"
    _write_bytes(tmp_path, "new.md", original)

    proposals, _ = propose_fixes(tmp_path)
    apply_proposal(tmp_path, proposals[0])

    raw = (tmp_path / "new.md").read_bytes()
    assert raw.replace(b"\r\n", b"").count(b"\n") == 0, "a lone LF was introduced"
    assert raw.count(b"\r\n") == original.count(b"\r\n") + 1
    meta, _ = parse_frontmatter(raw.decode("utf-8"))
    assert meta["valid_until"] == "2030-01-01"
    assert meta["supersedes"] == "old_thing_2026"


def test_apply_proposal_refuses_a_memo_it_cannot_decode(tmp_path):
    """A file `propose_fixes` could not read is exactly the file the overwrite guard cannot see.

    `propose_fixes` skips an undecodable memo, so it never enters `existing` and its authored
    `supersedes:` is invisible to the "refusing to overwrite" refusal — yet it can still be the
    TARGET of a passive-voice marker in another memo, and so still be chosen as `edit_file`.
    Writing then replaces a declared edge, because `parse_frontmatter` is last-wins, and appends
    another line every run since the file still will not decode. The refusal names the file.
    """
    _write_bytes(tmp_path, "evidence_2026.md",
                 b"# evidence\n\nThis is superseded by [[replacement_2026]].\n")
    latin1 = "---\nsupersedes: authored_target_2024\n---\ncaf\u00e9 na\u00efve\n".encode("latin-1")
    _write_bytes(tmp_path, "replacement_2026.md", latin1)

    proposals, _ = propose_fixes(tmp_path)
    assert [p.edit_file for p in proposals] == ["replacement_2026.md"], (
        "the undecodable file must still be the one selected, or this proves nothing"
    )

    with pytest.raises(UnreadableMemo, match="not valid UTF-8"):
        apply_proposal(tmp_path, proposals[0])

    assert (tmp_path / "replacement_2026.md").read_bytes() == latin1


def test_apply_proposal_rechecks_the_target_before_overwriting(tmp_path):
    """The corpus-wide scan's view of what is declared can be stale or incomplete.

    `propose_fixes` builds `existing` from the files it managed to read, at the time it read them.
    The re-check is against the file about to be written, immediately before writing it, which is
    the only view that cannot have gone out of date.
    """
    _write_bytes(tmp_path, "old_thing_2026.md", b"# old\n\nbody\n")
    _write_bytes(tmp_path, "new.md", b"# new\n\nThis supersedes [[old_thing_2026]].\n")
    proposals, _ = propose_fixes(tmp_path)
    assert proposals, "no proposal to apply"

    # something else declared the edge between the scan and the write
    (tmp_path / "new.md").write_bytes(
        b"---\nsupersedes: someone_elses_choice\n---\n# new\n\nThis supersedes [[old_thing_2026]].\n"
    )
    apply_proposal(tmp_path, proposals[0])
    meta, _ = parse_frontmatter((tmp_path / "new.md").read_text(encoding="utf-8"))
    assert meta["supersedes"] == ["someone_elses_choice", "old_thing_2026"], (
        "the edge declared after the scan must survive the write"
    )

    # ...and an empty declaration written in between is the human's, so it is refused.
    (tmp_path / "new.md").write_bytes(
        b"---\nsupersedes:\n---\n# new\n\nThis supersedes [[old_thing_2026]].\n"
    )
    before = (tmp_path / "new.md").read_bytes()
    with pytest.raises(UnreadableMemo, match="no reference"):
        apply_proposal(tmp_path, proposals[0])
    assert (tmp_path / "new.md").read_bytes() == before


def test_a_cr_terminated_memo_keeps_its_authored_frontmatter(tmp_path):
    """Every reader hands `parse_frontmatter` text from `read_text(newline=None)`, which has
    already turned a lone CR into LF — so a CR-terminated memo has frontmatter, and treating the
    file as one long line prepends a second block and orphans the authored `valid_until`."""
    _write_bytes(tmp_path, "old_thing_2026.md", b"# old\r\rbody\r")
    original = b"---\rvalid_until: 2020-01-01\r---\r# new\r\rThis supersedes [[old_thing_2026]].\r"
    _write_bytes(tmp_path, "new.md", original)

    proposals, _ = propose_fixes(tmp_path)
    apply_proposal(tmp_path, proposals[0])

    raw = (tmp_path / "new.md").read_bytes()
    assert raw.count(b"---") == 2, "a second frontmatter block was prepended"
    assert b"supersedes: old_thing_2026\r" in raw, "the inserted line is not CR-terminated"
    meta, _ = parse_frontmatter((tmp_path / "new.md").read_text(encoding="utf-8-sig"))
    assert meta["valid_until"] == "2020-01-01", "the authored validity bound was orphaned"
    assert meta["supersedes"] == "old_thing_2026"


# --- a filename that would inject a second line ------------------------------------------------


def _crafted_name(tmp_path, template):
    """A name carrying U+2028, PROVEN to exist on this filesystem under exactly that name.

    Three things this does that a bare `try: write except OSError: skip` did not. It asserts the
    created entry round-trips, because a mount that MANGLES the character rather than rejecting
    it would otherwise fail the caller with "not a file in the corpus", a reason that has nothing
    to do with the guard. It catches `ValueError` as well, since a non-UTF-8
    `sys.getfilesystemencoding()` raises `UnicodeEncodeError`, which is not an `OSError`. And it
    refuses to skip on POSIX, where the character is always legal, so the CI runner cannot
    quietly lose this coverage — a guard whose only test skips is a guard with no test.

    U+2028 is written `chr(0x2028)` because a literal one does not survive a paste: it degrades
    to a space, and every assertion here would then pass while testing nothing.
    """
    name = template.format(sep=chr(0x2028))
    probe = tmp_path / f"{name}.probe"
    try:
        probe.write_text("x", encoding="utf-8")
    except (OSError, ValueError) as exc:  # pragma: no cover - platform dependent
        if os.name == "nt":
            pytest.skip(f"this filesystem will not create a name containing U+2028: {exc}")
        raise
    assert probe.name in {p.name for p in tmp_path.iterdir()}, (
        "the filesystem mangled the crafted name, so this test would measure the wrong refusal"
    )
    probe.unlink()
    return name


def test_a_target_name_carrying_a_separator_is_reported_not_written(tmp_path):
    """A crafted FILENAME must not become a frontmatter line that splits.

    `propose_fixes` derives the written value from the file's own path, so the name is attacker
    controlled wherever memos are not all hand-authored. U+2028 is legal on NTFS and POSIX, and
    is spelled with `chr()` here because a literal one does not survive every paste.

    The refusal has to happen at PROPOSE time, reported like every other `Unfixable`, rather than
    only as the writer's own `ValueError`: `recall lint --fix` prints the plan before `--apply`
    writes anything, and a refusal the dry run cannot show is one the operator meets halfway
    through a corpus rewrite.
    """
    evil = _crafted_name(tmp_path, "evil{sep}injected_2026")
    _write(tmp_path, f"{evil}.md", "# evil\n\nthe superseded one")
    # ACTIVE voice: the referenced NAME becomes the written value, and here the reference and the
    # file share a name, so the crafted text reaches `insert_frontmatter_line` as the value while
    # `new.md` is the memo edited. The passive direction is covered below and is the worse of the
    # two, so neither stands in for the other.
    _write(tmp_path, "new.md", f"# new\n\nThis supersedes [[{evil}]].")

    proposals, unfixable = propose_fixes(tmp_path)

    assert proposals == [], "a name that would split the line must never reach the writer"
    assert any("line break" in u.reason for u in unfixable), (
        f"the refusal must be reported so the dry run can show it, got {unfixable!r}"
    )


def test_the_passive_direction_blames_the_memo_that_can_actually_be_fixed(tmp_path):
    """The crafted name reaches an INNOCENT memo, and the report must say whose fault it is.

    Passive voice makes the source memo's own path the written value (`value = name`), so the
    injected line lands in a memo whose author wrote nothing unusual. This is the wider blast
    radius of the two directions: in the active case the crafted text is at least named in the
    edited memo's own prose.

    Reporting `writer` here would send the operator to the victim, which is the one file they
    cannot fix — the offending name belongs to the source, and renaming that is the remedy.
    """
    evil = _crafted_name(tmp_path, "evil{sep}src_2026")
    _write(tmp_path, "victim_2026.md", "# victim\n\nbody")
    _write(tmp_path, f"{evil}.md", "# evil\n\nThis is superseded by [[victim_2026]].")

    proposals, unfixable = propose_fixes(tmp_path)

    assert proposals == [], "the innocent memo must not be written into"
    refusals = [u for u in unfixable if "line break" in u.reason]
    assert [u.file for u in refusals] == [f"{evil}.md"], (
        f"the refusal must name the memo whose path carries the separator, got {refusals!r}"
    )
    assert "victim_2026.md" in refusals[0].reason, "and must say where it would have been written"


def test_one_edge_spelled_twice_is_refused_once_and_never_also_proposed(tmp_path):
    """A refused spelling should yield to a writable spelling of the same resolved edge."""
    sub = _crafted_name(tmp_path, "0{sep}dir")
    (tmp_path / sub).mkdir()
    _write(tmp_path / sub, "alpha_2026.md", "# a\n\nThis is superseded by [[target_2026]].")
    _write(tmp_path, "target_2026.md", "# t\n\nThis supersedes [[alpha_2026]].")

    proposals, unfixable = propose_fixes(tmp_path)

    assert [(p.edit_file, p.target) for p in proposals] == [("target_2026.md", "alpha_2026")], (
        f"the edge is declarable from the clean spelling, got {proposals!r}"
    )
    assert unfixable == [], (
        f"one declarable edge needs no human, so nothing may be reported, got {unfixable!r}"
    )
# --- a name a memo can hold ---------------------------------------------------------------------
#
# A POSIX filename is bytes, and one that is not valid UTF-8 arrives as a lone surrogate through
# `Path.glob`'s surrogateescape. The PASSIVE branch writes the REFERRING memo's own path as the
# value of `supersedes:`, and `insert_frontmatter_line` encodes that as UTF-8 — so the apply loop
# died with an uncaught `UnicodeEncodeError`, AFTER earlier memos in the same run had already been
# rewritten and without the summary line the loop's own guard exists to print. The value is the
# only thing here that gets encoded; `edit_file` is a path that gets OPENED, and stays raw.

BAD = "bad\udcff_2026-03-01.md"


def _superseded_by_new(root, name):
    """`name` states that it is superseded by `new_2026-02-01.md`.

    Passive voice, so the edge belongs on the TARGET and its value is `name` — which is the
    spelling this corpus may not be able to write.
    """
    (root / name).write_bytes(b"Superseded by [[new_2026-02-01]].\n")
    (root / "new_2026-02-01.md").write_bytes(b"the newer one\n")


def test_propose_fixes_refuses_an_edge_valued_at_a_name_no_reader_resolves(tmp_path):
    """Refused at PROPOSE time, so the dry run says so before anything has been written.

    `lint`, `check`, `fix`, `store` and the reasoning graph all resolve a declared edge by
    comparing raw filenames, so no spelling of this name reads as an edge to all of them: the
    raw one cannot go into a UTF-8 memo, and the stand-in resolves for nobody. Proposing it
    would offer a reviewer an edge that can only ever be applied or refused, never resolved.
    """
    _superseded_by_new(tmp_path, BAD)

    proposals, unfixable = propose_fixes(tmp_path)

    assert proposals == [], "proposed an edge whose value no memo can carry"
    assert [u.file for u in unfixable] == [BAD]
    assert "not valid UTF-8" in unfixable[0].reason


def test_apply_proposal_refuses_a_target_it_cannot_encode(tmp_path):
    """The same guard at the WRITE boundary, because `apply_proposal` is reachable on its own.

    `UnreadableMemo` is the vocabulary the apply loop already catches and reports as SKIP, so a
    proposal built by hand cannot abort a run that has already rewritten memos — which is the
    failure being fixed, reachable without going through `propose_fixes` at all.
    """
    _superseded_by_new(tmp_path, BAD)
    target = tmp_path / "new_2026-02-01.md"
    before = target.read_bytes()

    with pytest.raises(UnreadableMemo, match="not valid UTF-8"):
        apply_proposal(tmp_path, Proposal(
            edit_file="new_2026-02-01.md",
            target=BAD,
            evidence_file=BAD,
            evidence="Superseded by [[new_2026-02-01]].",
        ))

    assert target.read_bytes() == before, "the memo was rewritten by a refused proposal"


def test_apply_proposal_refuses_a_stand_in_target(tmp_path):
    """The other spelling of the same file, and the one that encodes perfectly.

    A stand-in is what a reviewer reads in a report, so it is the spelling they can hand back,
    and `str.encode` has no complaint about it: every character is ordinary. It needs its own
    check and its own sentence, because "is not valid UTF-8" is false about the value in front
    of them and names nothing they could act on. What is wrong with it is that no reader of the
    corpus resolves it, which is the thing to say.
    """
    _superseded_by_new(tmp_path, BAD)
    target = tmp_path / "new_2026-02-01.md"
    before = target.read_bytes()
    stand_in = encodable_name(BAD)
    assert stand_in.encode("utf-8"), "the stand-in encodes; the other guard cannot see it"

    with pytest.raises(UnreadableMemo, match="stand-in"):
        apply_proposal(tmp_path, Proposal(
            edit_file="new_2026-02-01.md",
            target=stand_in,
            evidence_file=BAD,
            evidence="Superseded by [[new_2026-02-01]].",
        ))

    assert target.read_bytes() == before, "the memo was rewritten by a refused proposal"


def test_lint_fix_apply_finishes_the_run_when_one_memo_cannot_be_named(tmp_path, capsys):
    """Through `main()`, because a partial apply is what the user is left holding.

    The unnamable memo sorts between the two ordinary ones, so the loop had already rewritten
    `aaa` when it died. What made that the worst outcome rather than merely a bad one is the
    missing summary: the run printed no count, so the state of the corpus after it could only
    be recovered by reading every memo. The loop's own comment says its guard exists to prevent
    exactly this, and `UnicodeEncodeError` walked straight past it.
    """
    (tmp_path / "aaa_2026-05-01.md").write_bytes(b"Supersedes [[zzz_2026-04-01]].\n")
    (tmp_path / "zzz_2026-04-01.md").write_bytes(b"the older one\n")
    _superseded_by_new(tmp_path, BAD)

    selection = ",".join(p.id for p in propose_fixes(tmp_path)[0])
    main(["lint", str(tmp_path), "--fix", "--apply", selection])

    out = capsys.readouterr().out
    assert "wrote 1 edge(s)" in out, "the run ended without saying what it had written"
    meta, _ = parse_frontmatter((tmp_path / "aaa_2026-05-01.md").read_text(encoding="utf-8-sig"))
    assert meta["supersedes"] == "zzz_2026-04-01", "the ordinary edge was lost with the run"
    assert "supersedes:" not in (tmp_path / "new_2026-02-01.md").read_text(encoding="utf-8")


def test_a_memo_under_an_unnamable_directory_still_gets_its_edge(tmp_path):
    """Only the FILE's own name has to be spellable, not every directory above it.

    `supersedes_key` reduces a reference to the stem of its last segment, and every reader in
    the package compares through it, so `sub/old.md` and `old.md` name the same document to all
    of them. Refusing this would invent a restriction the package does not have, about a file
    whose own name was never the problem.
    """
    sub = tmp_path / "sub\udcff"
    sub.mkdir()
    _superseded_by_new(tmp_path, "sub\udcff/old_2026-03-01.md")

    proposals, unfixable = propose_fixes(tmp_path)

    assert [p.target for p in proposals] == ["old_2026-03-01.md"], f"refused, or wrote {unfixable}"
    apply_proposal(tmp_path, proposals[0])
    meta, _ = parse_frontmatter((tmp_path / "new_2026-02-01.md").read_text(encoding="utf-8-sig"))
    assert meta["supersedes"] == "old_2026-03-01.md"


def test_an_ordinary_directory_survives_into_the_written_value(tmp_path):
    """The trim above applies to the awkward name and to nothing else.

    A value that needs no trimming and gets one still reads the same to every resolver, and is
    still wrong: `lint`'s dedup recognises a declared edge by comparing the value, so a
    spelling that changes between runs is an edge re-proposed forever. Passes before the fix,
    and is here to keep the trim from widening into the ordinary case.
    """
    (tmp_path / "sub").mkdir()
    _superseded_by_new(tmp_path, "sub/old_2026-03-01.md")

    proposals, _ = propose_fixes(tmp_path)

    assert [p.target for p in proposals] == ["sub/old_2026-03-01.md"]


def test_the_memo_that_cannot_be_named_still_gains_its_own_edge(tmp_path):
    """The neighbouring case, which already worked and must keep working.

    Active voice puts the edge on the awkward memo ITSELF, and its target is an ordinary name.
    Nothing unnamable is written, so there is nothing to refuse: `edit_file` is only ever
    opened, and the filesystem is where that name came from. Passes before the fix; a guard
    written against the value rather than against the path is what keeps it passing.
    """
    (tmp_path / BAD).write_bytes(b"Supersedes [[zzz_2026-04-01]].\n")
    (tmp_path / "zzz_2026-04-01.md").write_bytes(b"the older one\n")

    proposals, _ = propose_fixes(tmp_path)

    assert [(p.edit_file, p.target) for p in proposals] == [(BAD, "zzz_2026-04-01")]
    apply_proposal(tmp_path, proposals[0])
    meta, _ = parse_frontmatter((tmp_path / BAD).read_text(encoding="utf-8-sig"))
    assert meta["supersedes"] == "zzz_2026-04-01"


# --- what the sentence asserts, and what a reviewer sees (supersession audit 2026-10-21) --------
#
# Red proof for this section, run on 2026-10-21. "Baseline" is master 67ffcce59 with only
# these tests copied in; a mutation is one edit to the production line named, run alone and then
# restored. Each failed in the assertion stated, and each passed again once restored.

#: The audit's scratch corpus, verbatim: the first memo negates its cue, the second conditions it.
#: Applied, both edges demoted a memo that was still current.
AUDIT_CORPUS = {
    "bench_note_2026-06-05.md": (
        "Benchmark note. This never supersedes [[deploy_plan_2026-06-01]]; it only adds numbers.\n"
    ),
    "deploy_plan_2026-06-01.md": (
        "---\nvalid_from: 2026-06-01\n---\n"
        "Current deploy plan. If the canary fails, this would be replaced by "
        "[[rollback_plan_2026-07-01]].\n"
    ),
    "rollback_plan_2026-07-01.md": "Rollback steps.\n",
}


@pytest.mark.parametrize("body", [
    "This never supersedes [[deploy_plan_2026-06-01]]; it only adds numbers.",
    "This is not superseded by [[new_plan_2026-02-02]].",
    "This isn't superseded by [[new_plan_2026-02-02]].",
    "This plan no longer supersedes [[old_plan_2026-01-01]].",
])
def test_a_negated_cue_proposes_no_edge(body):
    """Negation in the cue's own clause means the sentence denies the relation.

    Red: baseline, `tests/test_fix.py::test_a_negated_cue_proposes_no_edge` failed on every case
    with the reference returned as an edge; the target is `recall.fix._accept`, which had no
    negation check.
    """
    assert extract_edges(body) == ([], [])


@pytest.mark.parametrize("body", [
    "If the canary fails, this would be replaced by [[rollback_plan_2026-07-01]].",
    "If the canary fails, this is replaced by [[rollback_plan_2026-07-01]].",
    "This is replaced by [[rollback_plan_2026-07-01]] if the canary fails.",
    "This is replaced by [[rollback_plan_2026-07-01]] unless the vote fails.",
    "This is replaced by [[rollback_plan_2026-07-01]] should the canary fail.",
    "This might be superseded by [[new_plan_2026-02-02]].",
    "This could be replaced by [[new_plan_2026-02-02]].",
    "This is replaced by [[rollback_plan_2026-07-01]], if the canary fails.",
    "This replaces [[old_plan_2026-01-01]], unless the vote fails.",
    "Superseded by [[new_plan_2026-02-02]] (if approved).",
    "This is replaced by [[rollback_plan_2026-07-01]], should the canary fail.",
])
def test_a_conditional_cue_proposes_no_edge(body):
    """A modal or a condition, before the cue or after its reference, leaves it unasserted.

    Red: baseline, `tests/test_fix.py::test_a_conditional_cue_proposes_no_edge` failed on every
    case with the reference returned as a passive edge; target `recall.fix._accept`. The last four
    cases (a condition set off by a comma or a parenthesis, audit finding BUG-001 of 2026-10-21)
    also failed against branch head 4b68f972b, whose `recall.supersession_cues.unasserted` read a
    trailing condition only up to the next clause break.
    """
    assert extract_edges(body) == ([], [])


@pytest.mark.parametrize("body,expected", [
    ("This plan is no longer current, superseded by [[new_plan_2026-02-02]].",
     ([], ["new_plan_2026-02-02"])),
    ("Superseded by [[new_plan_2026-02-02]], which you should read first.",
     ([], ["new_plan_2026-02-02"])),
    ("Superseded by [[never-again_2026-02-02]].", ([], ["never-again_2026-02-02"])),
    ("Not used any more. Superseded by [[new_plan_2026-02-02]].", ([], ["new_plan_2026-02-02"])),
])
def test_a_negation_outside_the_cue_clause_keeps_the_cue(body, expected):
    """The refusal must not drop real cues: a negation in an earlier clause or sentence, a modal
    after the reference's clause, or a negation word inside a memo's own name.

    These pass on master, which refuses nothing, so the red proof is by mutation of
    `recall.supersession_cues.unasserted`. Judging negation over the whole sentence
    (`clause_start = sentence_start`) failed the first case with `([], []) == ([],
    ['new_plan_2026-02-02'])`. Removing the reference mask (`_masked` returning `text`, now the
    masking loop in `_window`) failed the third the same way.
    """
    assert extract_edges(body) == expected


def _corpus(root, files):
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8", newline="\n")


def test_the_audit_corpus_proposes_no_edge(tmp_path):
    """The two sentences that demoted a current memo, as files.

    Red: baseline, `tests/test_fix.py::test_the_audit_corpus_proposes_no_edge` failed with two
    proposals, `bench_note_2026-06-05.md` and `rollback_plan_2026-07-01.md` each gaining
    `supersedes: deploy_plan_2026-06-01`; target `recall.fix._accept` through `propose_fixes`.
    """
    _corpus(tmp_path, AUDIT_CORPUS)
    proposals, _ = propose_fixes(tmp_path)
    assert proposals == []


def test_propose_fixes_shows_the_sentence_that_states_the_edge(tmp_path):
    """`Proposal.evidence` is the sentence, on one line, not the bare reference.

    A reviewer shown `'new_decision_2026'` cannot tell "superseded by X" from "never superseded
    by X"; the sentence is what they judge.

    Red: baseline, `tests/test_fix.py::test_propose_fixes_shows_the_sentence_that_states_the_edge`
    failed with `evidence='new_decision_2026'`; target `recall.fix.propose_fixes`, which passed
    the reference where the field promised the matched phrase.
    """
    _corpus(tmp_path, {
        "old.md": "# old\n\nThe first call was\nwrong. Superseded by [[new_decision_2026]] after\nthe review.\n",
        "new_decision_2026.md": "# new\n\nthe current decision",
    })
    proposals, unfixable = propose_fixes(tmp_path)
    assert (proposals, unfixable) == ([Proposal(
        edit_file="new_decision_2026.md",
        target="old.md",
        evidence_file="old.md",
        evidence="Superseded by [[new_decision_2026]] after the review.",
    )], [])


def test_a_proposal_id_names_the_edge_and_the_sentence_a_reviewer_read():
    """An id from a dry run must not come to select a different edge, nor a changed sentence.

    Red: mutation of `recall.fix.Proposal.id` hashing only `edit_file` and `target`:
    `tests/test_fix.py::test_a_proposal_id_names_the_edge_and_the_sentence_a_reviewer_read`
    failed at the last assertion (the two ids were equal).
    """
    base = Proposal("new.md", "old", "new.md", "This supersedes [[old]].")
    assert base.id == Proposal("new.md", "old", "new.md", "This supersedes [[old]].").id
    assert len(base.id) == PROPOSAL_ID_HEX_DIGITS == 10 and int(base.id, 16) >= 0
    assert base.id != Proposal("new.md", "older", "new.md", "This supersedes [[old]].").id
    assert base.id != Proposal("new.md", "old", "new.md", "This never supersedes [[old]].").id


def test_apply_proposal_refuses_an_edge_that_closes_a_cycle(tmp_path):
    """`b supersedes c`, `c supersedes a`; declaring `a supersedes b` would close the loop.

    Lint reported such a cycle only after the write, and search abstains on every member.

    Red: baseline, `tests/test_fix.py::test_apply_proposal_refuses_an_edge_that_closes_a_cycle`
    failed with `DID NOT RAISE UnreadableMemo` and `a.md` rewritten; target
    `recall.fix.apply_proposal`, which had no cycle check. The refusal is a `SupersessionCycle`
    since CCA deferred finding CODE-011: red by mutation of `recall.fix.apply_proposal` raising
    `UnreadableMemo` for the cycle again, this test failed with that `UnreadableMemo` propagating
    out of `pytest.raises(SupersessionCycle)`.
    """
    from recall.lint import lint_corpus

    _corpus(tmp_path, {
        "a.md": "# a\n",
        "b.md": "---\nsupersedes: c.md\n---\n# b\n",
        "c.md": "---\nsupersedes: a.md\n---\n# c\n",
    })
    before = (tmp_path / "a.md").read_bytes()
    with pytest.raises(SupersessionCycle, match=r"cycle.*\(b -> c -> a\)"):
        apply_proposal(tmp_path, Proposal("a.md", "b", "a.md", "This supersedes [[b]]."))
    assert (tmp_path / "a.md").read_bytes() == before
    assert not any(i.code == "supersession-cycle" for i in lint_corpus(tmp_path))


def _ids(capsys, root):
    main(["lint", str(root), "--fix"])
    out = capsys.readouterr().out
    proposals, _ = propose_fixes(root)
    return out, {p.edit_file: p.id for p in proposals}


def _two_edges(root):
    _corpus(root, {
        "aaa_2026-05-01.md": "Supersedes [[zzz_2026-04-01]].\n",
        "zzz_2026-04-01.md": "the older one\n",
        "bbb_2026-05-01.md": "Supersedes [[yyy_2026-04-01]].\n",
        "yyy_2026-04-01.md": "the other older one\n",
    })


def test_lint_fix_dry_run_lists_each_edge_with_its_id_and_writes_nothing(tmp_path, capsys):
    """Red: mutation printing the proposal line without `[{p.id}]` in
    `recall.cli_commands.lint_check._cmd_lint`:
    `tests/test_fix.py::test_lint_fix_dry_run_lists_each_edge_with_its_id_and_writes_nothing`
    failed at the assertion that the id is on the proposal's line.
    """
    _two_edges(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.md")}
    out, ids = _ids(capsys, tmp_path)
    for name in ("aaa_2026-05-01.md", "bbb_2026-05-01.md"):
        assert f"[{ids[name]}] {name}: + supersedes:" in out
    assert "Supersedes [[zzz_2026-04-01]]." in out, "the sentence is shown, not the bare name"
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.md")} == before


def test_lint_fix_apply_writes_only_the_selected_edge(tmp_path, capsys):
    """Red: mutation looping over every proposal rather than the selection in
    `recall.cli_commands.lint_check._cmd_lint` (`for p in proposals:`):
    `tests/test_fix.py::test_lint_fix_apply_writes_only_the_selected_edge` failed at the
    summary line, the run having written both edges.
    """
    _two_edges(tmp_path)
    _out, ids = _ids(capsys, tmp_path)
    main(["lint", str(tmp_path), "--fix", "--apply", ids["aaa_2026-05-01.md"]])
    out = capsys.readouterr().out
    assert "wrote 1 edge(s), skipped 0; 1 not selected." in out
    meta, _ = parse_frontmatter((tmp_path / "aaa_2026-05-01.md").read_text(encoding="utf-8"))
    assert meta["supersedes"] == "zzz_2026-04-01"
    assert "supersedes:" not in (tmp_path / "bbb_2026-05-01.md").read_text(encoding="utf-8")


def test_a_bare_apply_writes_nothing(tmp_path, capsys):
    """`--apply` alone used to write every proposal; now it names nothing, so it is refused.

    Red: baseline, `tests/test_fix.py::test_a_bare_apply_writes_nothing` failed with `DID NOT
    RAISE SystemExit`, both edges written; target `recall.cli_commands.lint_check._cmd_lint`.
    """
    _two_edges(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.md")}
    with pytest.raises(SystemExit) as exc:
        main(["lint", str(tmp_path), "--fix", "--apply"])
    assert exc.value.code == 2
    assert "Nothing was written" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.md")} == before


def test_an_unknown_id_writes_nothing_at_all(tmp_path, capsys):
    """One stale id refuses the whole selection, so no part of it is written.

    Red: mutation dropping unknown ids instead of refusing, two edits in
    `recall.cli_commands.lint_check._cmd_lint` (`if unknown:` made `if False:`, and the selection
    filtered to known ids, `selected = [by_id[i] for i in wanted if i in by_id]`):
    `tests/test_fix.py::test_an_unknown_id_writes_nothing_at_all` failed with `DID NOT RAISE
    SystemExit`, `aaa_2026-05-01.md` having been rewritten. The refusal alone removed (`unknown =
    []`) raises `KeyError` at the selection instead, which writes nothing and is no red proof.
    """
    _two_edges(tmp_path)
    _out, ids = _ids(capsys, tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.md")}
    stale = "0123456789abcdef"[:PROPOSAL_ID_HEX_DIGITS]
    with pytest.raises(SystemExit) as exc:
        main(["lint", str(tmp_path), "--fix", "--apply", f"{ids['aaa_2026-05-01.md']},{stale}"])
    assert exc.value.code == 2
    assert f"no proposal {stale}" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.md")} == before


def test_apply_without_fix_is_refused(tmp_path, capsys):
    """Red: baseline, `tests/test_fix.py::test_apply_without_fix_is_refused` failed with `DID NOT
    RAISE SystemExit` (a bare `--apply` without `--fix` was ignored); target
    `recall.cli_commands.lint_check._cmd_lint`.
    """
    _two_edges(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["lint", str(tmp_path), "--apply"])
    assert exc.value.code == 2
    assert "add --fix" in capsys.readouterr().err


# --- audit fixes, 2026-10-21 (CCA run 20261021T132214Z) -------------------------------------------
#
# "Red" below is against branch head 4b68f972b, the code these tests protect before the audit
# fixes, unless a mutation is named.


@pytest.mark.parametrize("body", [
    "Nothing here replaces [[alpha_memo_2026]].",
    "This supersedes none of [[alpha_memo_2026]].",
    "No release supersedes [[alpha_memo_2026]] yet.",
    "This may be superseded by [[beta_memo_2026]].",
])
def test_nothing_none_no_and_may_propose_no_edge(body):
    """A negating determiner or `may` leaves the cue unasserted, like `not` and `might`.

    Red: `tests/test_fix.py::test_nothing_none_no_and_may_propose_no_edge` failed on every case
    with the reference returned as an edge; target `recall.supersession_cues._NEGATION` and
    `_MODAL` (audit finding BUG-007).
    """
    assert extract_edges(body) == ([], [])


def test_may_the_month_does_not_refuse_a_cue():
    """`may` is a modal only in lower case, so the month keeps a real cue.

    Passes at 4b68f972b, which refused nothing for `may`. Red by mutation of
    `recall.supersession_cues._MODAL` matching `may` case-insensitively: this test failed with
    `([], []) == (['alpha_memo_2026-05-01'], [])`.
    """
    assert extract_edges("This supersedes, as of May, [[alpha_memo_2026-05-01]].") == (
        ["alpha_memo_2026-05-01"], [],
    )


@pytest.mark.parametrize("body,expected", [
    ("## Why not the old plan\nThis supersedes [[old_plan_2026-01-01]].",
     (["old_plan_2026-01-01"], [])),
    ("# Never again\nSuperseded by [[new_plan_2026-03-01]].", ([], ["new_plan_2026-03-01"])),
])
def test_a_heading_above_the_cue_does_not_refuse_it(body, expected):
    """A heading is a line of its own, so its words never govern the sentence below it.

    Red: `tests/test_fix.py::test_a_heading_above_the_cue_does_not_refuse_it` failed on both
    cases with `([], [])`; target `recall.supersession_cues._SENTENCE_BREAK`, which broke before a
    heading and not after it (audit finding BUG-008). Master proposed both, so this was a
    regression of the gate.
    """
    assert extract_edges(body) == expected


def test_lint_fix_apply_judges_cycles_on_the_whole_corpus(tmp_path, capsys):
    """`--glob` chooses what is proposed; a cycle is judged on every memo under the root.

    The cycle runs through `other/mid`, outside the glob, and search reads it all the same.
    Driven through `main()`, because the narrowing came from the CLI passing `--glob` into the
    write: `apply_proposal` called with its default judged the whole corpus already.

    Red: branch head 4b68f972b,
    `tests/test_fix.py::test_lint_fix_apply_judges_cycles_on_the_whole_corpus` failed at the
    assertion that the memo is unchanged, `supersedes: old_2026-01-01` having been written; target
    `recall.cli_commands.lint_check._cmd_lint` passing `glob=args.glob` to
    `recall.fix.apply_proposal`, which built the cycle graph from it (audit finding STAKES-002).
    """
    from recall.lint import lint_corpus

    for sub in ("sub", "other"):
        (tmp_path / sub).mkdir()
    _corpus(tmp_path / "sub", {
        "new_2026-02-02.md": "This supersedes [[old_2026-01-01]].\n",
        "old_2026-01-01.md": "---\nsupersedes: mid_2026-01-15\n---\nold\n",
    })
    _corpus(tmp_path / "other", {"mid_2026-01-15.md": "---\nsupersedes: new_2026-02-02\n---\nmid\n"})
    proposals, _ = propose_fixes(tmp_path, glob="sub/*.md")
    assert [(p.edit_file, p.target) for p in proposals] == [("sub/new_2026-02-02.md", "old_2026-01-01")]
    before = (tmp_path / "sub" / "new_2026-02-02.md").read_bytes()

    # The glob leaves `mid` out, so lint reports `old`'s edge as dangling and exits 1 after the
    # apply has run: the exit is lint's own verdict, not the refusal under test.
    with pytest.raises(SystemExit) as exc:
        main(["lint", str(tmp_path), "--glob", "sub/*.md", "--fix", "--apply", proposals[0].id])
    assert exc.value.code == 1

    assert (tmp_path / "sub" / "new_2026-02-02.md").read_bytes() == before
    assert "would close a supersession cycle" in capsys.readouterr().out
    assert not any(i.code == "supersession-cycle" for i in lint_corpus(tmp_path))


def test_a_long_token_does_not_stall_extract_edges():
    """One untrusted memo with a long token must not stall `recall lint --fix`.

    Red: `tests/test_fix.py::test_a_long_token_does_not_stall_extract_edges` failed at the time
    bound (seconds, quadratic in the token) against 4b68f972b, which masked references with an
    unanchored pattern over the whole body; target `recall.fix._edges_with_evidence` and
    `recall.supersession_cues._REFERENCE` (audit findings SEC-001 and SEC-002).
    """
    import time

    body = "This supersedes [[old_plan_2026-01-01]]. " + "a" * 12000
    start = time.perf_counter()
    edges = extract_edges(body)
    assert time.perf_counter() - start < 2.0
    assert edges == (["old_plan_2026-01-01"], [])


def test_the_dry_run_escapes_control_characters(tmp_path, capsys):
    """The line a reviewer picks an id from shows what the id writes, escape sequences included.

    Red: `tests/test_fix.py::test_the_dry_run_escapes_control_characters` failed at the
    assertion that no ESC byte reached stdout; target the proposal line in
    `recall.cli_commands.lint_check._cmd_lint`, which printed the prose-derived target raw (audit
    finding SEC-003).
    """
    _corpus(tmp_path, {
        "bar_2026-02-01.md": "Supersedes [[\x1b[2K\x1b[8mq/foo_2026-01-01]].\n",
        "foo_2026-01-01.md": "the older one\n",
    })
    main(["lint", str(tmp_path), "--fix"])
    out = capsys.readouterr().out
    assert "+ supersedes:" in out, "the edge must still be proposed, so the line is exercised"
    assert "\x1b" not in out
    assert "\\x1b[2K" in out


# --- corrections from the regression review (L5.5) of the same run ------------------------------
#
# Each passes at 4b68f972b, which had no window and no bounded reference pattern; the red proof is
# against the first audit-fix version of `recall.supersession_cues`, named in each docstring.


def test_a_long_code_span_does_not_hide_a_negation():
    """A code span longer than any bound keeps its backticks paired, so a negation stays seen.

    Red: the first audit-fix version of `recall.supersession_cues._REFERENCE`, whose inline-code
    alternative was bounded to 200 characters:
    `tests/test_fix.py::test_a_long_code_span_does_not_hide_a_negation` failed with
    `(['old_plan_2026-01-01'], []) == ([], [])`: the long span went unmatched, the next two
    backticks paired across the prose, and `never` was masked.
    """
    command = "`" + "make " * 42 + "`"
    body = f"Run {command} first, and this never supersedes [[old_plan_2026-01-01]], see `x`."
    assert len(command) > 200
    assert extract_edges(body) == ([], [])


def test_a_wrapped_line_starting_with_an_issue_number_is_not_a_heading():
    """`#470:` at the start of a wrapped line is prose, so its negation still governs the cue.

    Red: the first audit-fix version of `recall.supersession_cues._SENTENCE_BREAK`, which ended a
    sentence after any line starting with `#`:
    `tests/test_fix.py::test_a_wrapped_line_starting_with_an_issue_number_is_not_a_heading` failed
    with `(['old_plan_2026-01-01'], []) == ([], [])`.
    """
    assert extract_edges("Agreed in\n#470: this never\nsupersedes [[old_plan_2026-01-01]].") == ([], [])


def test_a_cue_far_into_a_long_line_is_not_judged_on_a_partial_window():
    """A window opened mid-line may start inside a code span; such a cue is refused, not guessed.

    The line holds a 2,100-character code span, so a window opened 2,000 characters before the
    cue starts inside it, reads its closing backtick as an opening one, and pairs it with the
    backtick of `x`, masking `never`.

    Red: the first audit-fix version of `recall.supersession_cues._window`, which opened at
    `cue - _WINDOW` wherever that fell:
    `tests/test_fix.py::test_a_cue_far_into_a_long_line_is_not_judged_on_a_partial_window` failed
    with `(['old_plan_2026-01-01'], []) == ([], [])`.
    """
    body = "`" + "b" * 2100 + "` then this never supersedes [[old_plan_2026-01-01]], see `x`."
    assert extract_edges(body) == ([], [])


def test_lint_fix_apply_judges_cycles_on_the_glob_too(tmp_path, capsys):
    """A `--glob` that selects other files adds them to the cycle graph instead of being ignored.

    Passes at 4b68f972b, which judged on the caller's glob alone. Red by mutation of
    `recall.fix.apply_proposal` judging on the default glob only (`globs` made `(DEFAULT_GLOB,)`,
    as the first audit-fix version did):
    `tests/test_fix.py::test_lint_fix_apply_judges_cycles_on_the_glob_too` failed at the
    assertion that the memo is unchanged.
    """
    _corpus(tmp_path, {
        "new_2026-02-02.txt": "This supersedes [[old_2026-01-01.txt]].\n",
        "old_2026-01-01.txt": "---\nsupersedes: new_2026-02-02.txt\n---\nold\n",
    })
    proposals, _ = propose_fixes(tmp_path, glob="**/*.txt")
    assert [(p.edit_file, p.target) for p in proposals] == [("new_2026-02-02.txt", "old_2026-01-01.txt")]
    before = (tmp_path / "new_2026-02-02.txt").read_bytes()

    main(["lint", str(tmp_path), "--glob", "**/*.txt", "--fix", "--apply", proposals[0].id])

    assert (tmp_path / "new_2026-02-02.txt").read_bytes() == before
    assert "would close a supersession cycle" in capsys.readouterr().out


def test_the_dry_run_escapes_the_evidence_file(tmp_path, capsys, monkeypatch):
    """The `because` line under an id is escaped too: it could otherwise move the cursor up and
    rewrite the id line above it.

    The evidence file is a corpus filename, and on POSIX a filename can hold ESC; Windows cannot
    create one, so the proposal is injected rather than read from disk.

    The escape bytes are counted rather than searched for, so a failure never prints them: an
    assertion diff that echoes a carriage return and a cursor move garbles the report it fails in.

    Red: branch head 4b68f972b and the first audit-fix round (before the architect gate's REVISE
    of CCA run 20261021T132214Z), `tests/test_fix.py::test_the_dry_run_escapes_the_evidence_file`
    failed at the escape-byte count (`assert 2 == 0`); target the `because` line in
    `recall.cli_commands.lint_check._cmd_lint`, which printed `p.evidence_file` raw.
    """
    _corpus(tmp_path, {"a_2026-01-01.md": "Supersedes [[c_2026-01-01]].\n"})
    spoofed = Proposal("a_2026-01-01.md", "c_2026-01-01", "b\x1b[1A\r\x1b[2K.md", "Supersedes c.")
    monkeypatch.setattr("recall.fix.propose_fixes", lambda path, glob="**/*.md": ([spoofed], []))

    main(["lint", str(tmp_path), "--fix"])

    out = capsys.readouterr().out
    assert "because " in out, "the line under test must be printed"
    assert out.count("\x1b") == 0, "an escape byte reached the terminal"
    assert out.count("\r") == 0, "a carriage return reached the terminal"
    assert "\\x1b[1A" in out


# --- CODE-002: a condition before a semicolon (2026-10-21) ----------------------------------------
#
# The gate ended a sentence at a semicolon, so a leading "If X;" fell outside the span it judged
# and the cue after it was accepted as asserted. The wider evidence a reviewer sees still showed the
# "If", which is why the display stays wide; the gate now reads the condition itself.


@pytest.mark.parametrize("body", [
    "If the canary fails; this is replaced by [[rollback_plan_2026-07-01]].",
    "Unless the vote passes; superseded by [[new_plan_2026-02-02]].",
])
def test_a_condition_before_a_semicolon_still_governs_the_cue(body):
    """A leading if/unless governs the clause after its semicolon.

    Red: branch head 5a4aa2e85,
    `tests/test_fix.py::test_a_condition_before_a_semicolon_still_governs_the_cue` failed on both
    cases with the reference returned as a passive edge; target
    `recall.supersession_cues.unasserted`, which looked for a condition only after the last
    semicolon before the cue.
    """
    assert extract_edges(body) == ([], [])


def test_a_negation_before_a_semicolon_does_not_govern_the_cue():
    """A negation stays clause-scoped: a semicolon still ends its reach.

    Passes at 5a4aa2e85. Red by mutation of `recall.supersession_cues.unasserted` reading negation
    across the semicolon (`clause_start` searched from the `_CONDITION_BREAK` sentence start
    instead of `sentence_start`):
    `tests/test_fix.py::test_a_negation_before_a_semicolon_does_not_govern_the_cue` failed with
    `([], []) == ([], ['new_plan_2026-02-02'])`.
    """
    assert extract_edges("We decided not to ship it; superseded by [[new_plan_2026-02-02]].") == (
        [], ["new_plan_2026-02-02"],
    )


def test_a_condition_after_a_semicolon_following_the_reference_does_not_refuse_the_cue():
    """After the reference, a semicolon still ends the cue's sentence: a later "if" is another
    clause's condition.

    Passes at 5a4aa2e85. Red by mutation of `recall.supersession_cues.unasserted` ending the tail
    at the condition boundary instead (`_SENTENCE_BREAK.search(masked, ref_end)` made
    `_CONDITION_BREAK.search(masked, ref_end)`):
    `tests/test_fix.py::test_a_condition_after_a_semicolon_following_the_reference_does_not_refuse_the_cue`
    failed with `([], []) == ([], ['new_plan_2026-02-02'])`.
    """
    assert extract_edges("Superseded by [[new_plan_2026-02-02]]; see it if you need the history.") == (
        [], ["new_plan_2026-02-02"],
    )


# --- a wrapped line starting with `#470` is prose, above the cue as well (2026-10-21) ------------


@pytest.mark.parametrize("body", [
    "If the vote passes this lands in PR\n#470 and replaces [[old_plan_2026-01-01]].",
    "This plan never lands as\n#470 and replaces [[old_plan_2026-01-01]].",
])
def test_a_wrapped_issue_number_does_not_cut_off_what_governs_the_cue(body):
    """A line that starts with `#470` continues the sentence above it, so its "If" or "never"
    still governs the cue.

    Reported by the deferred-findings session of 2026-10-21.

    Red: branch head 8e10eea6a,
    `tests/test_fix.py::test_a_wrapped_issue_number_does_not_cut_off_what_governs_the_cue` failed
    on both cases with `(['old_plan_2026-01-01'], []) == ([], [])`; target
    `recall.supersession_cues._BREAKS`, whose `\\n(?=[ \\t]*#)` ended a sentence before any line
    starting with `#`.
    """
    assert extract_edges(body) == ([], [])


def test_a_heading_after_the_cue_still_ends_its_sentence():
    """A real heading below the cue, even the last line of a memo, is not part of the cue's
    sentence, so a condition written in it does not refuse the cue.

    Passes at 8e10eea6a. Red by mutation of `recall.supersession_cues._BREAKS` dropping the break
    before a heading line altogether:
    `tests/test_fix.py::test_a_heading_after_the_cue_still_ends_its_sentence` failed with
    `([], []) == ([], ['new_plan_2026-02-02'])`, the heading's "If" having been read as the cue's.
    """
    assert extract_edges("Superseded by [[new_plan_2026-02-02]]\n## If anything breaks") == (
        [], ["new_plan_2026-02-02"],
    )


# --- deferred audit fixes, 2026-10-21 (CCA run 20261021T200057Z) ----------------------------------
#
# "Red" below is against 8e10eea6a, the branch head before these fixes, with only the two names
# this module imports from `recall.fix` added (`PROPOSAL_ID_HEX_DIGITS`, `SupersessionCycle`, no
# behaviour), unless a mutation is named.


def test_an_id_copied_with_its_brackets_selects_the_edge(tmp_path, capsys):
    """The dry run prints `[id]`, and the id copied with its brackets selects the same edge.

    Red: baseline, `tests/test_fix.py::test_an_id_copied_with_its_brackets_selects_the_edge`
    failed with `SystemExit: 2` ("no proposal [..."); target
    `recall.cli_commands.lint_check._selected_ids` (CCA deferred finding ENV-003).
    """
    _two_edges(tmp_path)
    _out, ids = _ids(capsys, tmp_path)
    main(["lint", str(tmp_path), "--fix", "--apply", f"[{ids['aaa_2026-05-01.md']}]"])
    assert "wrote 1 edge(s), skipped 0; 1 not selected." in capsys.readouterr().out
    meta, _ = parse_frontmatter((tmp_path / "aaa_2026-05-01.md").read_text(encoding="utf-8"))
    assert meta["supersedes"] == "zzz_2026-04-01"


def test_a_repeated_apply_writes_nothing(tmp_path, capsys):
    """`--apply a --apply b` kept only b and wrote it, saying nothing about a.

    Red: baseline, `tests/test_fix.py::test_a_repeated_apply_writes_nothing` failed with `DID NOT
    RAISE SystemExit`; target the `--apply` option in `recall.cli_commands.lint_check.register`
    (CCA deferred finding ENV-003).
    """
    _two_edges(tmp_path)
    _out, ids = _ids(capsys, tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.md")}
    with pytest.raises(SystemExit) as exc:
        main([
            "lint", str(tmp_path), "--fix",
            "--apply", ids["aaa_2026-05-01.md"], "--apply", ids["bbb_2026-05-01.md"],
        ])
    assert exc.value.code == 2
    assert "give --apply once" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.md")} == before


def test_an_id_two_proposals_share_writes_nothing(tmp_path, capsys, monkeypatch):
    """An id is a 40-bit prefix, so a chosen sentence can give a second proposal the id of a
    benign one; such an id names no one edge, and the whole selection is refused.

    Red: baseline, `tests/test_fix.py::test_an_id_two_proposals_share_writes_nothing` failed with
    `DID NOT RAISE SystemExit`; target `recall.cli_commands.lint_check._cmd_lint`, whose id map
    kept the last proposal (CCA deferred finding SEC-004).
    """
    _two_edges(tmp_path)
    monkeypatch.setattr(Proposal, "id", property(lambda self: "a" * PROPOSAL_ID_HEX_DIGITS))
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.md")}
    with pytest.raises(SystemExit) as exc:
        main(["lint", str(tmp_path), "--fix", "--apply", "a" * PROPOSAL_ID_HEX_DIGITS])
    assert exc.value.code == 2
    assert "names no one edge" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.md")} == before


@pytest.mark.parametrize("body", [
    "This is not (as of today) superseded by [[new_plan_2026-02-02]].",
    "It is not, however, superseded by [[new_plan_2026-02-02]].",
    "This never (in practice) replaces [[old_plan_2026-01-01]].",
    "This has not (as of today) been superseded by [[new_plan_2026-02-02]].",
    "It is not, however, being replaced by [[new_plan_2026-02-02]].",
    "This would, however, be replaced by [[new_plan_2026-02-02]].",
])
def test_an_aside_between_a_negation_and_the_cue_does_not_hide_the_negation(body):
    """A parenthesis or a short aside between commas does not end the clause it interrupts.

    Red: baseline, `tests/test_fix.py::test_an_aside_between_a_negation_and_the_cue_does_not_hide_the_negation`
    failed on every case with the reference returned as an edge; target
    `recall.supersession_cues.unasserted`, whose clause began after the aside's last comma or
    parenthesis (CCA deferred finding BUG-006). The last three cases, an aside before the `be`,
    `being` or `been` that leads into the cue, failed in the same way against the first version of
    the fix, whose `recall.supersession_cues._ASIDE` had to end at the cue itself (architect gate,
    run 20261021T200057Z).
    """
    assert extract_edges(body) == ([], [])


@pytest.mark.parametrize("body,expected", [
    ("This plan is no longer current, superseded by [[new_plan_2026-02-02]].",
     ([], ["new_plan_2026-02-02"])),
    ("Decided Monday, after review, this supersedes [[old_plan_2026-01-01]].",
     (["old_plan_2026-01-01"], [])),
    ("This (the new plan) supersedes [[old_plan_2026-01-01]].", (["old_plan_2026-01-01"], [])),
    ("This is no longer current (decided Monday) and is superseded by [[new_plan_2026-02-02]].",
     ([], ["new_plan_2026-02-02"])),
])
def test_a_single_comma_or_an_aside_with_no_negation_keeps_the_cue(body, expected):
    """A single comma still ends the clause, and an aside with nothing negated refuses nothing.

    Passes at baseline. Red by mutation of `recall.supersession_cues._clause_start` returning the
    sentence start (`return sentence_start`), so the whole sentence before the cue is judged:
    `tests/test_fix.py::test_a_single_comma_or_an_aside_with_no_negation_keeps_the_cue` failed on
    the first case with `([], []) == ([], ['new_plan_2026-02-02'])`. The last case, an aside
    followed by words other than `be`, `being` or `been`, is red by mutation of `_ASIDE` letting
    any words follow the aside (`(?:(?:been|being|be)\\s+)?` made `(?:\\w+\\s+)*`).
    """
    assert extract_edges(body) == expected


def test_apply_proposal_refuses_a_memo_saved_during_the_cycle_check(tmp_path, monkeypatch):
    """The cycle check reads the whole corpus; a save made meanwhile is not overwritten.

    Red: baseline, `tests/test_fix.py::test_apply_proposal_refuses_a_memo_saved_during_the_cycle_check`
    failed with `DID NOT RAISE UnreadableMemo`; target `recall.fix.apply_proposal`, which wrote
    the bytes it read before the scan (CCA deferred finding BUG-011).
    """
    import recall.fix as fix

    _corpus(tmp_path, {"a.md": "# a\nThis supersedes [[b]].\n", "b.md": "# b\n"})
    saved = b"# a\nEdited by someone else while the check ran.\n"
    real = fix.corpus_frontmatter

    def scan_while_someone_saves(root, glob="**/*.md", **options):
        (tmp_path / "a.md").write_bytes(saved)
        return real(root, glob, **options)

    monkeypatch.setattr(fix, "corpus_frontmatter", scan_while_someone_saves)
    with pytest.raises(UnreadableMemo, match="changed while its edge was being checked"):
        apply_proposal(tmp_path, Proposal("a.md", "b", "a.md", "This supersedes [[b]]."))
    assert (tmp_path / "a.md").read_bytes() == saved


def test_apply_proposal_refuses_a_memo_removed_during_the_cycle_check(tmp_path, monkeypatch):
    """A memo deleted while the corpus is scanned is reported as SKIP, not written back.

    Red: mutation of `recall.fix.apply_proposal` reading the memo again without catching
    `OSError` (the `try` around `f.read_bytes()` removed):
    `tests/test_fix.py::test_apply_proposal_refuses_a_memo_removed_during_the_cycle_check` failed
    with `FileNotFoundError` escaping instead of the `UnreadableMemo` the apply loop reports.
    """
    import recall.fix as fix

    _corpus(tmp_path, {"a.md": "# a\nThis supersedes [[b]].\n", "b.md": "# b\n"})
    real = fix.corpus_frontmatter

    def scan_while_someone_deletes(root, glob="**/*.md", **options):
        found = real(root, glob, **options)
        (tmp_path / "a.md").unlink()
        return found

    monkeypatch.setattr(fix, "corpus_frontmatter", scan_while_someone_deletes)
    with pytest.raises(UnreadableMemo, match="could not be read again"):
        apply_proposal(tmp_path, Proposal("a.md", "b", "a.md", "This supersedes [[b]]."))
    assert not (tmp_path / "a.md").exists()


# --- the readers before a cue are bounded (CCA deferred finding PERF-002) -------------------------


def _old_sentence_around(text, start, end):
    """`recall.lint.sentence_around` as it was before PERF-002, the reference for equality."""
    from recall.lint import _SENTENCE_END

    left = 0
    for boundary in _SENTENCE_END.finditer(text, 0, start):
        left = boundary.end()
    following = _SENTENCE_END.search(text, end)
    return text[left: following.start() if following else len(text)]


def _old_is_reported_speech(body, marker_start):
    """Full-scan oracle, with STAKES-001's reference-aware clause boundaries."""
    import recall.fix as fix
    from recall.supersession_cues import _REFERENCE

    masked = list(body)
    for pattern in (_REFERENCE, fix._OTHER_DOC, fix._REF_MASK_RE):
        for match in pattern.finditer(body):
            masked[match.start():match.end()] = "\0" * len(match.group())
    head = "".join(masked[:marker_start])
    cut = max((head.rfind(c) for c in fix._CLAUSE_END), default=-1)
    return bool(fix._OTHER_DOC.search(body, cut + 1, marker_start))


def _old_hedged_before(body, marker_start):
    """The hedge half of `recall.fix._is_hedged` as it was before PERF-002."""
    import recall.fix as fix

    return bool(fix._HEDGE_BEFORE.search(body[:marker_start]))


_PIECES = [
    "a", "b", "word", "x1", " ", "  ", "\t", "\n", "\n\n", "\n- ", "\n12. ", "\n# ", "\n#", ". ",
    "! ", "?\" ", ".) ", ".", "-", "—", ";", ":", "*", "#", "1", "22", "[[memo]]", "note",
    "notes.md", "long_name.md", "partially ", "possibly\n", "effectively  ", "xpartially ",
    "Mostly\t", "supersedes ", " ", " ",
]


@pytest.mark.parametrize("lookback", [1, 3, 8, 40])
def test_the_bounded_readers_return_what_the_full_scans_returned(monkeypatch, lookback):
    """Bounding the reads before a cue changes no result, on any text.

    The window is shrunk so short random texts reach every path: a boundary or clause end inside
    the window, none there (the fallback to a full scan), and a window that begins inside a run of
    characters a sentence end can hold. 4,000 texts per window, from a fixed seed.

    Red: mutation of `recall.lint.sentence_around` starting its bounded scan at
    `start - SENTENCE_LOOKBACK` instead of after a character no sentence end can hold
    (`first = start - SENTENCE_LOOKBACK`):
    `tests/test_fix.py::test_the_bounded_readers_return_what_the_full_scans_returned` failed at the
    `sentence_around` assertion (windows 3, 8 and 40 seen). Red also by mutation of
    `recall.fix._is_reported_speech` dropping its fallback (`elif lo:` made `elif False:`), failing
    at the `_is_reported_speech` assertion (windows 1 and 8 seen), and of `recall.fix._hedged_before`
    searching from the whitespace run itself (`max(0, run - _HEDGE_WORD_MAX)` made `run`), failing
    at the hedge assertion (windows 8 and 40 seen).
    """
    import random

    import recall.fix as fix
    import recall.lint as lint

    monkeypatch.setattr(lint, "SENTENCE_LOOKBACK", lookback)
    monkeypatch.setattr(fix, "SENTENCE_LOOKBACK", lookback)
    rng = random.Random(20261021 + lookback)
    for _ in range(4000):
        body = "".join(rng.choice(_PIECES) for _ in range(rng.randint(0, 60)))
        start = rng.randint(0, len(body))
        end = rng.randint(start, len(body))
        assert lint.sentence_around(body, start, end) == _old_sentence_around(body, start, end), (
            body, start, end,
        )
        assert fix._is_reported_speech(body, start) == _old_is_reported_speech(body, start), (
            body, start,
        )
        assert fix._hedged_before(body, start) == _old_hedged_before(body, start), (body, start)


class _ReadSpans:
    """A compiled pattern that records how much text each scan and each search was given."""

    def __init__(self, pattern):
        self._pattern = pattern
        self.scans = []
        self.searches = []

    @staticmethod
    def _span(string, pos, endpos):
        return (len(string) if endpos is None else endpos) - pos

    def finditer(self, string, pos=0, endpos=None):
        self.scans.append(self._span(string, pos, endpos))
        return self._pattern.finditer(string, pos, len(string) if endpos is None else endpos)

    def search(self, string, pos=0, endpos=None):
        self.searches.append(self._span(string, pos, endpos))
        return self._pattern.search(string, pos, len(string) if endpos is None else endpos)


def test_the_text_before_each_cue_is_read_within_a_window(monkeypatch):
    """A memo of many short sentences, each a cue, is read before each cue only within the
    window: the sentence start and the hedge are looked for behind the cue, not from the start.

    Measured once each on the author's workstation, `extract_edges` on 2,000 and 8,000 such
    sentences took 9.45 s and 138.7 s before, 2.37 s and 8.96 s after.

    Red: baseline 19965673c, with only the names these tests read added (the two `recall.fix`
    names this module imports and `recall.lint.SENTENCE_LOOKBACK`, no behaviour),
    `tests/test_fix.py::test_the_text_before_each_cue_is_read_within_a_window` failed at the
    `sentence_around` assertion, the longest scan before a cue being the whole text before the
    last one; target `recall.lint.sentence_around` and `recall.fix._is_hedged`.
    """
    import recall.fix as fix
    import recall.lint as lint

    body = "This supersedes [[alpha_memo_2026-01-01]].\n" * 200
    sentence_ends = _ReadSpans(lint._SENTENCE_END)
    hedges = _ReadSpans(fix._HEDGE_BEFORE)
    monkeypatch.setattr(lint, "_SENTENCE_END", sentence_ends)
    monkeypatch.setattr(fix, "_HEDGE_BEFORE", hedges)
    active, _passive = extract_edges(body)
    assert len(active) == 200
    # `finditer` is the scan behind a cue; `search` looks forward, to the next sentence end.
    assert max(sentence_ends.scans) <= lint.SENTENCE_LOOKBACK
    assert max(hedges.searches) <= 64


def test_lint_fix_batch_reuses_the_corpus_graph(tmp_path, capsys, monkeypatch):
    """Cites red_proofs.toml#supersession-apply-shares-corpus-graph."""
    from collections import Counter

    from recall import fix, memo_graph

    _two_edges(tmp_path)
    _out, ids = _ids(capsys, tmp_path)
    scan = fix.corpus_frontmatter
    build = memo_graph.supersession_graph_of
    calls = Counter()

    def count_scan(*args, **kwargs):
        calls["scan"] += 1
        return scan(*args, **kwargs)

    def count_graph(*args, **kwargs):
        calls["graph"] += 1
        return build(*args, **kwargs)

    monkeypatch.setattr(fix, "corpus_frontmatter", count_scan)
    monkeypatch.setattr(memo_graph, "supersession_graph_of", count_graph)
    main(["lint", str(tmp_path), "--fix", "--apply", ",".join(ids.values())])

    assert "wrote 2 edge(s), skipped 0; 0 not selected." in capsys.readouterr().out
    for name, predecessor in (
        ("aaa_2026-05-01.md", "zzz_2026-04-01"),
        ("bbb_2026-05-01.md", "yyy_2026-04-01"),
    ):
        meta, _ = parse_frontmatter((tmp_path / name).read_text(encoding="utf-8"))
        assert meta["supersedes"] == predecessor
    assert calls == {"scan": 1, "graph": 1}


def test_lint_fix_batch_checks_later_edges_and_keeps_applying(tmp_path, capsys, monkeypatch):
    from recall import fix

    _corpus(tmp_path, {name: "A memo.\n" for name in ("alpha.md", "beta.md", "later.md", "older.md")})
    first = Proposal("alpha.md", "beta", "alpha.md", "Alpha supersedes beta")
    cycle = Proposal("beta.md", "alpha", "beta.md", "Beta supersedes alpha")
    independent = Proposal("later.md", "older", "later.md", "Later supersedes older")
    proposals = (first, cycle, independent)
    monkeypatch.setattr(fix, "propose_fixes", lambda *args, **kwargs: (proposals, []))
    before = (tmp_path / "beta.md").read_bytes()
    main(["lint", str(tmp_path), "--fix", "--apply", ",".join(p.id for p in proposals)])

    out = capsys.readouterr().out
    assert "SKIP beta.md:" in out
    assert "cycle" in out
    assert "wrote 2 edge(s), skipped 1; 0 not selected." in out
    assert (tmp_path / "beta.md").read_bytes() == before
    for name, predecessor in (("alpha.md", "beta"), ("later.md", "older")):
        meta, _ = parse_frontmatter((tmp_path / name).read_text(encoding="utf-8"))
        assert meta["supersedes"] == predecessor


def test_lint_fix_batch_refreshes_after_an_editor_writes(tmp_path, capsys, monkeypatch):
    from recall import fix

    _corpus(tmp_path, {name: "A memo.\n" for name in ("alpha.md", "beta.md", "child.md", "older.md")})
    first = Proposal("alpha.md", "beta", "alpha.md", "Alpha supersedes beta")
    second = Proposal("older.md", "child", "older.md", "Older supersedes child")
    monkeypatch.setattr(fix, "propose_fixes", lambda *args, **kwargs: ([first, second], []))
    publish = fix.atomic_write_bytes

    def publish_then_edit(path, updated):
        publish(path, updated)
        if path.name == "alpha.md":
            (tmp_path / "child.md").write_text("---\nsupersedes: older\n---\n", encoding="utf-8")

    monkeypatch.setattr(fix, "atomic_write_bytes", publish_then_edit)
    before = (tmp_path / "older.md").read_bytes()
    main(["lint", str(tmp_path), "--fix", "--apply", f"{first.id},{second.id}"])

    out = capsys.readouterr().out
    assert "SKIP older.md:" in out
    assert "wrote 1 edge(s), skipped 1; 0 not selected." in out
    assert (tmp_path / "older.md").read_bytes() == before


def test_lint_fix_batch_updates_every_alias_of_the_written_memo(tmp_path, capsys, monkeypatch):
    from recall import fix

    _corpus(tmp_path, {"shared.txt": "A shared memo.\n", "older.md": "An older memo.\n"})
    for name in ("first_alias.md", "second_alias.md"):
        try:
            (tmp_path / name).symlink_to(tmp_path / "shared.txt")
        except OSError as exc:
            pytest.skip(f"Cannot create memo symlinks: {exc}")
    first = Proposal("first_alias.md", "older", "first_alias.md", "The shared memo supersedes older")
    second = Proposal("older.md", "second_alias", "older.md", "Older supersedes the shared memo")
    monkeypatch.setattr(fix, "propose_fixes", lambda *args, **kwargs: ([first, second], []))
    before = (tmp_path / "older.md").read_bytes()
    main(["lint", str(tmp_path), "--fix", "--apply", f"{first.id},{second.id}"])

    out = capsys.readouterr().out
    assert "SKIP older.md:" in out
    assert "wrote 1 edge(s), skipped 1; 0 not selected." in out
    assert (tmp_path / "older.md").read_bytes() == before
    for name in ("first_alias.md", "second_alias.md"):
        meta, _ = parse_frontmatter((tmp_path / name).read_text(encoding="utf-8"))
        assert meta["supersedes"] == "older"


@pytest.mark.parametrize("first_refused", [False, True])
def test_lint_fix_batch_rechecks_a_memo_that_was_temporarily_unreadable(
    tmp_path, capsys, monkeypatch, first_refused,
):
    """Cites red_proofs.toml#supersession-apply-refreshes-unreadable-corpus."""
    from pathlib import Path

    from recall import fix

    _corpus(tmp_path, {
        "alpha.md": "The first memo.\n",
        "beta.md": "An independent predecessor.\n",
        "child.md": "---\nsupersedes: older\n---\n",
        "older.md": "The older memo.\n",
    })
    first = Proposal("alpha.md", "alpha" if first_refused else "beta", "alpha.md", "A reviewed first edge")
    second = Proposal("older.md", "child", "older.md", "A reviewed second edge")
    monkeypatch.setattr(fix, "propose_fixes", lambda *args, **kwargs: ([first, second], []))
    scan = fix.corpus_frontmatter
    read_text = Path.read_text
    scanning = False
    read_failed = False

    def in_writer_scan(*args, **kwargs):
        nonlocal scanning
        scanning = True
        try:
            return scan(*args, **kwargs)
        finally:
            scanning = False

    def fail_one_read(path, *args, **kwargs):
        nonlocal read_failed
        if scanning and path.name == "child.md" and not read_failed:
            read_failed = True
            raise OSError("Temporary read failure")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(fix, "corpus_frontmatter", in_writer_scan)
    monkeypatch.setattr(Path, "read_text", fail_one_read)
    before = (tmp_path / "older.md").read_bytes()
    main(["lint", str(tmp_path), "--fix", "--apply", f"{first.id},{second.id}"])

    out = capsys.readouterr().out
    assert read_failed
    assert "SKIP older.md:" in out
    assert f"wrote {int(not first_refused)} edge(s), skipped {1 + int(first_refused)};" in out
    assert (tmp_path / "older.md").read_bytes() == before


def test_lint_fix_batch_refuses_a_proposal_when_scan_omits_a_memo(tmp_path, capsys, monkeypatch):
    """Cites red_proofs.toml#supersession-apply-refuses-incomplete-corpus-scan."""
    from recall import confinement, fix

    _corpus(tmp_path, {
        "alpha.md": "The first memo.\n",
        "beta.md": "An independent predecessor.\n",
        "child.md": "---\nsupersedes: older\n---\n",
        "older.md": "The older memo.\n",
    })
    first = Proposal("alpha.md", "beta", "alpha.md", "A reviewed first edge")
    second = Proposal("older.md", "child", "older.md", "A reviewed second edge")
    monkeypatch.setattr(fix, "propose_fixes", lambda *args, **kwargs: ([first, second], []))
    scan = fix.corpus_frontmatter
    within = confinement.within
    scanning = False
    omitted = False

    def in_writer_scan(*args, **kwargs):
        nonlocal scanning
        scanning = True
        try:
            return scan(*args, **kwargs)
        finally:
            scanning = False

    def omit_one_memo(root, path):
        nonlocal omitted
        if scanning and path == tmp_path / "child.md" and not omitted:
            omitted = True
            return None
        return within(root, path)

    monkeypatch.setattr(fix, "corpus_frontmatter", in_writer_scan)
    monkeypatch.setattr(confinement, "within", omit_one_memo)
    before = {name: (tmp_path / name).read_bytes() for name in ("alpha.md", "older.md")}
    main(["lint", str(tmp_path), "--fix", "--apply", f"{first.id},{second.id}"])

    out = capsys.readouterr().out
    assert omitted
    assert "SKIP alpha.md: the corpus scan missed a memo" in out
    assert "SKIP older.md:" in out and "cycle" in out
    assert "wrote 0 edge(s), skipped 2; 0 not selected." in out
    assert {name: (tmp_path / name).read_bytes() for name in before} == before
