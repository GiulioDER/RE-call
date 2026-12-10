import os
import subprocess
import sys
from collections.abc import Iterator

import pytest

from recall._env import load_dotenv


@pytest.fixture(autouse=True)
def _isolated_environ() -> Iterator[None]:
    """Remove new dotenv keys. Monkeypatch restores the keys that tests unset."""
    existing_keys = set(os.environ)
    try:
        yield
    finally:
        for key in os.environ.keys() - existing_keys:
            del os.environ[key]


def test_a_key_loaded_here_does_not_outlive_its_test():
    """Pytest teardown removes dotenv keys and preserves pytest's current phase.

    red_proofs.toml#env-loader-test-leaks-loaded-key
    red_proofs.toml#env-loader-test-rewinds-pytest-phase
    """
    keys = ("RECALL_DSN", "RECALL_TAG")
    environment = os.environ.copy()
    for key in (*keys, "PYTEST_ADDOPTS"):
        environment.pop(key, None)

    probe = (
        "import os, sys\n"
        "import pytest\n"
        "phases = []\n"
        "@pytest.fixture(scope='session', autouse=True)\n"
        "def observe_teardown():\n"
        "    yield\n"
        "    phases.append(os.environ.get('PYTEST_CURRENT_TEST', '').rsplit(' ', 1)[-1])\n"
        "status = pytest.main(sys.argv[1:], plugins=[sys.modules[__name__]])\n"
        "if status:\n    raise SystemExit(status)\n"
        f"leaked = [key for key in {keys!r} if key in os.environ]\n"
        "if leaked:\n    raise AssertionError(f'Dotenv keys leaked: {leaked}')\n"
        "if phases != ['(teardown)']:\n"
        "    raise AssertionError(f'Unexpected pytest teardown phase: {phases}')\n"
    )
    producer = f"{__file__}::test_load_dotenv_reads_a_value_that_is_only_a_comment_as_empty"
    result = subprocess.run(
        [sys.executable, "-c", probe, "-q", "--noconftest", "-p", "no:xdist",
         "-p", "no:randomly", "-p", "no:cacheprovider", "-o", "addopts=", producer],
        capture_output=True, text=True, env=environment, timeout=60,
    )
    assert result.returncode == 0 and "1 passed" in result.stdout, result.stdout + result.stderr


def test_load_dotenv_parses_and_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('FOO=bar\n# a comment\nBAZ="q u x"\nEXISTING=fromfile\n', encoding="utf-8")
    monkeypatch.delenv("FOO", raising=False)
    monkeypatch.delenv("BAZ", raising=False)
    monkeypatch.setenv("EXISTING", "keep")

    load_dotenv(env)

    assert os.environ["FOO"] == "bar"
    assert os.environ["BAZ"] == "q u x"
    assert os.environ["EXISTING"] == "keep"  # already-set var is not overridden


def test_load_dotenv_missing_file_is_noop(tmp_path):
    load_dotenv(tmp_path / "does_not_exist.env")  # must not raise


def test_load_dotenv_repeated_key_resolves_to_first_occurrence(tmp_path, monkeypatch):
    # A rewrite once collected lines into a dict and silently flipped this to last-wins,
    # with nothing here to catch it. `recall/setup.py` appends a `# recall setup` block to
    # the END of an existing .env, so a hand-written line above the block must keep winning.
    env = tmp_path / ".env"
    env.write_text("K=first\nK=second\n", encoding="utf-8")
    monkeypatch.delenv("K", raising=False)

    load_dotenv(env)

    assert os.environ["K"] == "first"


def test_load_dotenv_bad_byte_on_an_already_set_key_does_not_poison_the_rest(tmp_path, monkeypatch):
    # A key that is already exported was never going to be applied, so a NUL on ITS line must
    # not fail keys that would have been applied. Checking validity before checking whether a
    # line matters previously discarded an otherwise-clean file over a byte nothing would read.
    env = tmp_path / ".env"
    env.write_text("ALREADY=x\x00y\nLATER=must_arrive\n", encoding="utf-8")
    monkeypatch.setenv("ALREADY", "pre-set-by-shell")
    monkeypatch.delenv("LATER", raising=False)

    load_dotenv(env)

    assert os.environ["ALREADY"] == "pre-set-by-shell"
    assert os.environ["LATER"] == "must_arrive"


def test_load_dotenv_bad_byte_on_a_key_that_would_apply_discards_the_whole_file(
    tmp_path, monkeypatch
):
    # All-or-nothing for the keys that actually matter: a NUL on a line that WOULD have been
    # applied must raise, and nothing from the file — including earlier valid lines — applies.
    env = tmp_path / ".env"
    env.write_text("EARLY=would_apply\nBROKEN=a\x00b\n", encoding="utf-8")
    monkeypatch.delenv("EARLY", raising=False)
    monkeypatch.delenv("BROKEN", raising=False)

    with pytest.raises(ValueError, match="embedded null character"):
        load_dotenv(env)

    assert "EARLY" not in os.environ  # partial application would be worse than none


def test_the_loader_undoes_exactly_what_the_writer_escaped(tmp_path, monkeypatch):
    """A value written by `_quote_env` must come back identical, escapes and all.

    The loader used to strip the surrounding quotes and stop. That leaves the backslashes in
    place, and `.strip('"')` then removes every trailing quote it finds, including the one an
    escape belonged to, so a value containing a quote came back both mangled and a character
    short. The reasoning arm added the first free text prompts feeding this path, a base URL
    and a model id, so it is now reachable by typing rather than only in theory.
    """
    written = {
        "Q_QUOTE": 'my model "quoted"',
        "Q_BACKSLASH": "C:\\models\\bge",
        "Q_NEWLINE": "first\nsecond",
        "Q_HASH": "has # hash",
        "Q_SPACE": "with space",
        "Q_PLAIN": "plain-value",
        "Q_EMPTY": "",
    }
    from recall.setup import _quote_env

    env = tmp_path / ".env"
    env.write_text(
        "\n".join(f"{k}={_quote_env(v)}" for k, v in written.items()) + "\n",
        encoding="utf-8",
    )
    for key in written:
        monkeypatch.delenv(key, raising=False)

    load_dotenv(env)

    for key, value in written.items():
        assert os.environ[key] == value, f"{key} did not survive the round trip"


def test_a_hand_written_unbalanced_quote_reads_as_it_always_did(tmp_path, monkeypatch):
    """Fixing the round trip must not change how an existing hand-written file is read.

    The writer only ever emits a matched pair, so unbalanced quoting can only come from somebody
    editing `.env` themselves. Those files worked before, and an upgrade that silently reinterprets
    them would break a working install for a reason the reader cannot see. Only a properly quoted
    value changed behaviour.
    """
    env = tmp_path / ".env"
    env.write_text(
        'OPEN_ONLY="postgresql://example/db\n'
        'CLOSE_ONLY=postgresql://example/db"\n'
        "BARE=postgresql://example/db\n",
        encoding="utf-8",
    )
    for key in ("OPEN_ONLY", "CLOSE_ONLY", "BARE"):
        monkeypatch.delenv(key, raising=False)

    load_dotenv(env)

    assert os.environ["OPEN_ONLY"] == "postgresql://example/db"
    assert os.environ["CLOSE_ONLY"] == "postgresql://example/db"
    assert os.environ["BARE"] == "postgresql://example/db"


def test_load_dotenv_reads_a_value_that_is_only_a_comment_as_empty(tmp_path, monkeypatch):
    """CCA deferred pass over PR 942 (run 20261028T193207Z), CODE-001.

    Invariant: `KEY= # comment` sets KEY to the empty string, as python-dotenv reads it from
    1.2.4 on, and `KEY=#x` (no space) keeps `#x`. Failure caught: recall's loader set
    RECALL_DSN to the text `# unset`, which skips the CLI's local default, while the benchmark
    loaders read the same line as empty. Red against the pre-fix `recall._env._unquote`, on
    "a value that is only a comment was read as the comment".
    """
    env = tmp_path / ".env"
    env.write_text("RECALL_DSN= # unset\nRECALL_TAG=#x\n", encoding="utf-8")
    monkeypatch.delenv("RECALL_DSN", raising=False)
    monkeypatch.delenv("RECALL_TAG", raising=False)

    load_dotenv(env)

    assert os.environ["RECALL_DSN"] == "", "a value that is only a comment was read as the comment"
    assert os.environ["RECALL_TAG"] == "#x"



def test_dotenv_uses_windows_environment_key_identity(tmp_path, monkeypatch):
    """red_proofs.toml#dotenv-windows-key-identity"""
    from types import SimpleNamespace

    from recall import _env

    class WindowsEnvironment(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key.upper(), value)

    environ = WindowsEnvironment()
    monkeypatch.setattr(_env, "os", SimpleNamespace(name="nt", environ=environ))
    path = tmp_path / ".env"
    path.write_text("Recall_Tag=first\nRECALL_TAG=second\n", encoding="utf-8")

    load_dotenv(path)

    assert environ == {"RECALL_TAG": "first"}


def test_dotenv_rolls_back_after_environment_rejection(tmp_path, monkeypatch):
    """red_proofs.toml#dotenv-assignment-rollback"""
    from types import SimpleNamespace

    from recall import _env

    class RejectingEnvironment(dict):
        def __setitem__(self, key, value):
            if key == "RECALL_REJECT":
                raise ValueError("the platform rejected this environment assignment")
            super().__setitem__(key, value)

    environ = RejectingEnvironment(RECALL_EXISTING="exported")
    monkeypatch.setattr(_env, "os", SimpleNamespace(name="nt", environ=environ))
    path = tmp_path / ".env"
    path.write_text(
        "RECALL_EXISTING=from file\nRECALL_FIRST=added\nRECALL_REJECT=rejected\nRECALL_LAST=unreached\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="platform rejected"):
        load_dotenv(path)

    assert environ == {"RECALL_EXISTING": "exported"}


def test_tenant_atomic_rescue_modes_use_the_shared_vocabulary(monkeypatch):
    """red_proofs.toml#atomic-rescue-tenant-shares-modes"""
    from recall import _env

    monkeypatch.setattr(_env, "_ATOMIC_RESCUE_MODES", (*_env._ATOMIC_RESCUE_MODES, "trial"))
    try:
        modes = _env.atomic_rescue_modes_by_tenant(
            {"RECALL_ATOMIC_RESCUE_MODE_BY_TENANT": "org:team:trial"}
        )
    except ValueError as error:
        raise AssertionError(f"the tenant parser rejected a shared mode: {error}") from error
    assert modes == {"org:team": "trial"}
