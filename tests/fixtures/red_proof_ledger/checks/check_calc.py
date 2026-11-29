"""Checks for `pkg.calc`. Named check_*.py so the main suite never collects them."""

import os
import subprocess
import sys
import time

import pytest

from pkg.calc import add, codec_name, describe, make_resource, pause_seconds, scale


@pytest.fixture
def resource():
    return make_resource()["ready"]


def test_adds():
    assert add(2, 3) == 5


def test_describes_as_text():
    assert isinstance(describe(1), str)


def test_scales():
    assert scale(3) == 6


def test_uses_resource(resource):
    assert resource is True


def test_codec_round_trips():
    codec = pytest.importorskip(codec_name())
    assert codec.loads(codec.dumps([1])) == [1]


def test_pauses_then_passes():
    time.sleep(pause_seconds())
    assert True


def test_child_env_then_adds():
    assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    assert os.environ.get("PYTHONUTF8") == "1"
    assert os.environ.get("RED_PROOF_EXTRA") == "seen"
    assert add(1, 1) == 2


def test_spawns_a_sleeper_when_paused():
    pause = pause_seconds()
    if pause:
        sleeper = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with open(os.environ["RED_PROOF_PID_FILE"], "w", encoding="utf-8") as out:
            out.write(str(sleeper.pid))
    time.sleep(pause)
