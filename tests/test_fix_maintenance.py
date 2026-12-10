import threading
from concurrent.futures import ThreadPoolExecutor

from recall import fix
from recall.fix import Proposal, SupersessionCycle, apply_proposal, propose_fixes


def test_repair_uses_prose_instead_of_fenced_examples(tmp_path):
    """Cites red_proofs.toml#supersession-proposals-ignore-fences."""
    (tmp_path / "old.md").write_text("# Old", encoding="utf-8")
    (tmp_path / "sample.md").write_text(
        "# Example\n\n```text\nThis supersedes [[old]].\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "update.md").write_text("# Update\n\nThis supersedes [[old]].\n", encoding="utf-8")
    (tmp_path / "split.md").write_text(
        "# Split\n\nThis is superseded\n```text\nexample\n```\nby [[update]].\n",
        encoding="utf-8",
    )
    proposals, _ = propose_fixes(tmp_path)
    assert [(proposal.edit_file, proposal.target) for proposal in proposals] == [("update.md", "old")]


def test_simultaneous_repairs_validate_against_the_current_corpus(tmp_path, monkeypatch):
    """Cites red_proofs.toml#supersession-lock-covers-validation-and-write."""
    for name in ("alpha.md", "beta.md"):
        (tmp_path / name).write_text("# Memo\n", encoding="utf-8")
    first = Proposal("alpha.md", "beta", "alpha.md", "Alpha supersedes beta")
    second = Proposal("beta.md", "alpha", "beta.md", "Beta supersedes alpha")
    first_checked = threading.Event()
    second_checked = threading.Event()
    original = fix.cycle_refusal

    def observe(documents, edit_file, target):
        refusal = original(documents, edit_file, target)
        if edit_file == first.edit_file:
            first_checked.set()
            second_checked.wait(0.5)
        else:
            second_checked.set()
        return refusal

    monkeypatch.setattr(fix, "cycle_refusal", observe)

    def try_apply(proposal):
        try:
            apply_proposal(tmp_path, proposal)
        except SupersessionCycle:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_write = pool.submit(try_apply, first)
        assert first_checked.wait(3)
        second_write = pool.submit(try_apply, second)
        results = [first_write.result(timeout=3), second_write.result(timeout=3)]
    assert results == [True, False]
