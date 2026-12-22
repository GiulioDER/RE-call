"""What the installer needs to know about the machine, beyond what `recall.setup` already probes.

`recall.setup.probe_hardware` reports CPU count, GPU name, free disk and internet, and it stays
the authority on those. `SystemProbe` carries one rather than replacing it, and adds the three
facts an installer cannot proceed without:

* **RAM.** Nothing in the tree measured it, so every choice was gated on disk alone. A machine can
  clear a 4 GB disk floor and still be unable to hold a reranker and a database at once.
* **Docker.** Installed and running are different states, and the second is the documented Windows
  surprise: installing Docker Desktop does not start it.
* **Which Python this is.** The Microsoft Store build sandboxes and rewrites file paths, so
  `recall index` on a real folder finds nothing and exits 0. That is the worst class of failure
  this project has, because it is silent.

**Every probe returns rather than raises.** This follows `_probe_gpu`, which wraps every branch: a
half-installed `torch`, a hung `docker`, a `/proc` that is not there. Unknown is a useful answer and
is represented as `None`; a traceback during preflight ends an install over a diagnostic.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from typing import Any

from recall import setup_choices
from recall.setup_choices import HardwareProbe
from recall.setup_choices import (
    COMFORTABLE_RAM_BYTES as COMFORTABLE_RAM_BYTES,
    RAM_REPORTING_SLACK_BYTES as RAM_REPORTING_SLACK_BYTES,
    heavy_local_models_are_feasible as heavy_local_models_are_feasible,
)
from recall._env import refuse_current_directory_executables
from recall.embedding_providers.local import default_fastembed_cache_dir

#: The bound on the Docker daemon probe. Preflight is allowed to be wrong about Docker; it is not
#: allowed to hang, so a timeout reads as "not running" rather than as an error. Twenty seconds is
#: `recall.quickstart`'s bound for the same `docker version` call, measured there 2026-08-25 at a
#: median of 0.48s (slowest sample 3.53s); `docker info` took a median of 14.11s, spread 4.01s to
#: 56.36s, so the old 8s bound reported a healthy, busy daemon as not running.
DOCKER_TIMEOUT_SECONDS = 20.0

#: The oldest Docker Compose the generated stack runs on: `up --wait` needs 2.1.1, and the
#: top-level `name:` that `recall.wizard.stack.compose_document` writes needs 2.3.3.
MIN_COMPOSE_VERSION = (2, 3, 3)

#: Below this the install is refused rather than merely warned about: PostgreSQL in a container,
#: an embedder and the OS do not coexist under it.
MIN_RAM_BYTES = 4 * 1024**3

#: Path fragments that identify the Microsoft Store interpreter. Matched case-insensitively
#: against `sys.executable`. `WindowsApps` covers both the per-user shim directory and the
#: `Program Files\WindowsApps` install root.
_STORE_PYTHON_MARKERS = ("windowsapps",)


@dataclass(frozen=True)
class SystemProbe:
    """Everything preflight established, with `None` meaning "could not tell"."""

    hardware: HardwareProbe
    total_ram_bytes: int | None
    available_ram_bytes: int | None
    docker_installed: bool
    docker_running: bool
    wsl2_available: bool | None
    virtualization_enabled: bool | None
    python_executable: str
    python_is_store_build: bool
    #: The Docker Compose v2 plugin's version, or None when it could not be read. Only probed
    #: when the daemon answered, since Compose cannot be asked anything without it.
    docker_compose_version: tuple[int, int, int] | None = None
    #: True only when `docker compose` positively failed (the plugin is absent). An unreadable
    #: answer (a timeout, unexpected output) stays False, because unknown is never a blocker.
    docker_compose_missing: bool = False


def _run(command: list[str], timeout: float) -> subprocess.CompletedProcess[str] | None:
    """Run `command`, returning None on any failure at all. Never raises."""
    refuse_current_directory_executables()
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            # The `except Exception` below would swallow a platform-codec decode failure into
            # `None`, which reads here as "the probe found nothing" rather than "the probe could
            # not read the answer". Decoding explicitly keeps those two apart.
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except Exception:  # BROAD-CATCH: fail-open
        return None


def _read_proc_meminfo() -> dict[str, int]:
    """`/proc/meminfo` as bytes per key. Empty when unreadable."""
    values: dict[str, int] = {}
    try:
        raw = Path("/proc/meminfo").read_text(encoding="utf-8")
    except Exception:  # BROAD-CATCH: fail-open
        return values
    for line in raw.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if not parts:
            continue
        try:
            # Every numeric line in /proc/meminfo is in kB, and the ones without a unit are counts
            # rather than sizes, so they are skipped rather than guessed at.
            if len(parts) > 1 and parts[1].lower() == "kb":
                values[key.strip()] = int(parts[0]) * 1024
        except ValueError:
            continue
    return values


def _windows_memory_status() -> tuple[int, int] | None:
    """Total and available physical bytes via GlobalMemoryStatusEx. None on any failure.

    ctypes rather than psutil, so this adds no dependency to a package whose install footprint is
    the thing the wizard is trying to keep small.
    """
    # The guard opens BEFORE the import and before the Structure subclass. Defining a
    # `ctypes.Structure` computes its layout at class-creation time, which calls `ctypes.sizeof`,
    # so a class statement here is executable code that can raise — a `try` placed after it looks
    # like it covers the function and does not. Found by the test for this guard rather than by
    # reading it.
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        windll = getattr(ctypes, "windll")
        if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullTotalPhys), int(status.ullAvailPhys)
    except Exception:  # BROAD-CATCH: fail-open
        # Owns its own guard rather than relying on `probe_ram`'s. The docstring promises "None on
        # any failure", and a promise kept only by the current single caller is one added caller
        # away from being false. `ctypes.windll` does not exist off Windows, `import ctypes` can
        # fail on a stripped build, and an FFI failure raises OSError.
        return None


def probe_ram() -> tuple[int | None, int | None]:
    """Total and available physical memory in bytes, `(None, None)` when it cannot be read.

    `None` rather than `0` deliberately: zero would compare as a real measurement below every
    threshold, so an unreadable value would silently refuse the install on a machine that is fine.
    """
    try:
        if sys.platform == "win32":
            return _windows_memory_status() or (None, None)
        if sys.platform.startswith("linux"):
            info = _read_proc_meminfo()
            total = info.get("MemTotal")
            available = info.get("MemAvailable", info.get("MemFree"))
            return (total or None), (available or None)
        if sys.platform == "darwin":
            result = _run(["sysctl", "-n", "hw.memsize"], timeout=5.0)
            if result and result.returncode == 0:
                return int(result.stdout.strip()), None
    except Exception:  # BROAD-CATCH: fail-open
        return None, None
    return None, None


def probe_docker() -> tuple[bool, bool]:
    """`(installed, running)`. A timeout or any error reads as installed-but-not-running.

    The two are kept apart because the remedies differ and the second is the documented Windows
    surprise: installing Docker Desktop does not start it, and the error a user then sees names
    the daemon rather than the application they need to launch.
    """
    # `shutil.which` searches the current directory first on Windows too, unless this is set.
    refuse_current_directory_executables()
    try:
        if not shutil.which("docker"):
            return False, False
    except Exception:  # BROAD-CATCH: fail-open
        return False, False
    # `version`, not `info`: one round trip to the daemon rather than a whole system inventory,
    # whose cost grows with what is on the machine. See DOCKER_TIMEOUT_SECONDS.
    result = _run(["docker", "version", "--format", "{{.Server.Version}}"], DOCKER_TIMEOUT_SECONDS)
    return True, bool(result and result.returncode == 0)


def probe_compose() -> tuple[bool, tuple[int, int, int] | None]:
    """`(missing, version)` for the Docker Compose v2 plugin. Never raises.

    `missing` is True only when `docker compose` ran and failed, which is what an absent plugin
    does; a Linux Docker Engine from distro packages often ships without it, and `docker compose`
    then fails only after the stack file is written. A timeout or an answer that does not parse
    is unknown: `(False, None)`. The version is the leading `major.minor.patch`, so `v2.29.7`,
    `2.29.7-desktop.1` and Ubuntu's `2.24.6+ds1-0ubuntu1~22.04.1` all read.
    """
    import re

    result = _run(["docker", "compose", "version", "--short"], DOCKER_TIMEOUT_SECONDS)
    if result is None:
        return False, None
    if result.returncode != 0:
        return True, None
    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", (result.stdout or "").strip())
    if match is None:
        return False, None
    return False, (int(match[1]), int(match[2]), int(match[3]))


def probe_wsl2() -> bool | None:
    """Whether a WSL2 distribution is available. `None` off Windows, where it does not apply."""
    try:
        if sys.platform != "win32":
            return None
        refuse_current_directory_executables()
        if not shutil.which("wsl"):
            return False
    except Exception:  # BROAD-CATCH: fail-open
        return None
    result = _run(["wsl", "--status"], timeout=10.0)
    return bool(result and result.returncode == 0)


def probe_virtualization(*, docker_running: bool = False) -> bool | None:
    """Whether hardware virtualization is enabled. `None` when it cannot be determined.

    Docker Desktop cannot run without it, and it is disabled in firmware often enough to be worth
    naming before the Docker install fails with a message about Hyper-V.

    `docker_running` short-circuits the whole probe, for both speed and accuracy. A running Linux
    container engine is *proof* that virtualization is enabled, whereas `systeminfo` is an
    inference from text that takes ten to twenty seconds to produce. Asking the slow question after
    the fast one has already answered it would make preflight feel frozen for no added certainty.
    """
    if docker_running:
        return True
    try:
        if sys.platform != "win32":
            return None
    except Exception:  # BROAD-CATCH: fail-open
        return None
    # `systeminfo` is slow but present on every Windows edition, and its wording is stable.
    result = _run(["systeminfo"], timeout=60.0)
    # `isinstance` as well as truthiness: the parsing below is outside the `except` above, so a
    # `stdout` that is None or bytes would raise out of a probe that promises never to.
    if not result or result.returncode != 0 or not isinstance(result.stdout, str):
        return None
    text = result.stdout.lower()
    if "virtualization enabled in firmware: yes" in text:
        return True
    if "virtualization enabled in firmware: no" in text:
        return False
    # A machine already running Hyper-V reports the requirements as met by the hypervisor instead.
    if "hyper-v requirements" in text and "hypervisor has been detected" in text:
        return True
    return None


def probe_store_python() -> bool:
    """Whether this interpreter is the Microsoft Store build.

    Its path sandboxing rewrites file access, so indexing a real folder finds nothing and reports
    success — the failure mode `site/troubleshooting.html` documents as "Python works, but indexing
    a folder finds nothing". Detected by path because that is what the troubleshooting page tells a
    user to check, and the two agreeing matters more than a cleverer test.
    """
    try:
        executable = (sys.executable or "").lower()
    except Exception:  # BROAD-CATCH: fail-open
        return False
    return any(marker in executable for marker in _STORE_PYTHON_MARKERS)


def _probe_gpu() -> str | None:
    try:
        import torch
    except Exception:  # BROAD-CATCH: fail-open
        torch = None
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return str(torch.cuda.get_device_name(0))
        except Exception:  # BROAD-CATCH: fail-open
            pass
        try:
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "apple mps"
        except Exception:  # BROAD-CATCH: fail-open
            pass
    if shutil.which("nvidia-smi"):
        return "nvidia-smi"
    return None


def _probe_internet(url: str = "https://pypi.org", timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout):  # noqa: S310 - install-time probe
            return True
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _probe_total_ram() -> int | None:
    """Total physical memory, `None` when it cannot be read. Never raises."""
    try:
        return probe_ram()[0]
    except Exception:  # BROAD-CATCH: fail-open
        return None


def probe_hardware(path: Path | None = None) -> HardwareProbe:
    root = path or Path.cwd()
    free_bytes = shutil.disk_usage(root).free
    fastembed_available = setup_choices.module_available("fastembed")
    fastembed_free_bytes = None
    if fastembed_available:
        try:
            cache = (default_fastembed_cache_dir() or Path(gettempdir())).resolve()
            while not cache.exists() and cache != cache.parent:
                cache = cache.parent
            fastembed_free_bytes = shutil.disk_usage(cache).free
        except (OSError, RuntimeError):
            fastembed_free_bytes = 0
    return HardwareProbe(
        cpu_count=os.cpu_count(),
        gpu=_probe_gpu(),
        free_bytes=free_bytes,
        internet=_probe_internet(),
        fastembed_available=fastembed_available,
        sentence_transformers_available=setup_choices.module_available("sentence_transformers"),
        total_ram_bytes=_probe_total_ram(),
        fastembed_free_bytes=fastembed_free_bytes,
    )


def probe_system(path: Path | None = None) -> SystemProbe:
    """Everything above, in one call. Never raises."""
    total, available = probe_ram()
    try:
        hardware = probe_hardware(path)
    except Exception:  # BROAD-CATCH: fail-open
        hardware = HardwareProbe(
            cpu_count=os.cpu_count(),
            gpu=None,
            free_bytes=0,
            internet=False,
            fastembed_available=False,
            sentence_transformers_available=False,
            total_ram_bytes=total,
        )
    docker_installed, docker_running = probe_docker()
    try:
        executable = sys.executable or ""
    except Exception:  # BROAD-CATCH: fail-open
        executable = ""
    return SystemProbe(
        hardware=hardware,
        total_ram_bytes=total,
        available_ram_bytes=available,
        docker_installed=docker_installed,
        docker_running=docker_running,
        wsl2_available=probe_wsl2(),
        virtualization_enabled=probe_virtualization(docker_running=docker_running),
        python_executable=executable,
        python_is_store_build=probe_store_python(),
        **_compose_fields(docker_running),
    )


def _compose_fields(docker_running: bool) -> dict[str, Any]:
    """The two `SystemProbe` Compose fields, probed only when the daemon answered."""
    missing, version = probe_compose() if docker_running else (False, None)
    return {"docker_compose_missing": missing, "docker_compose_version": version}


def blockers(system: SystemProbe, *, needs_docker: bool = True) -> list[str]:
    """Every condition that would stop the install, each naming its own remedy.

    Reports all of them rather than the first. `_why_unavailable` in `recall/setup_choices.py` exists
    because a note naming the usual blocker, to somebody whose real blocker is different, sends
    them to fix the wrong thing; the same applies here and more expensively, because these are
    fixed before the install rather than during it.

    An unknown value is never a blocker. Refusing to install because a probe could not read
    `systeminfo` would fail closed on a diagnostic. `needs_docker=False` is an install against an
    existing database (`dsn`), which runs no container, so the Docker, Compose and virtualization
    conditions do not apply to it.
    """
    found: list[str] = []
    # The same reporting slack as `heavy_local_models_are_feasible`, so a machine sold with 4 GB,
    # which reads as somewhat under 4 GiB, is not refused; one GiB keeps it in and a 3 GB one out.
    if (
        system.total_ram_bytes is not None
        and system.total_ram_bytes < MIN_RAM_BYTES - RAM_REPORTING_SLACK_BYTES
    ):
        # Floored, not rounded, so the figure printed can never reach the floor it is said to miss.
        gib = math.floor(system.total_ram_bytes / 1024**3 * 10) / 10
        found.append(
            f"This machine reports {gib:.1f} GiB of memory, below the {MIN_RAM_BYTES // 1024**3} GiB "
            "needed to run PostgreSQL and an embedding model together."
        )
    if needs_docker and not system.docker_installed:
        found.append(
            "Docker was not found. RE-call stores its index in PostgreSQL with pgvector, which "
            "the installer runs as a container."
        )
    elif needs_docker and not system.docker_running:
        found.append(
            "Docker is installed but its daemon is not responding. Installing Docker Desktop does "
            "not start it: launch it once and let it finish starting."
        )
    elif needs_docker and (
        system.docker_compose_missing
        or (
            system.docker_compose_version is not None
            and system.docker_compose_version < MIN_COMPOSE_VERSION
        )
    ):
        found_version = (
            "it is missing"
            if system.docker_compose_version is None
            else "this machine has " + ".".join(map(str, system.docker_compose_version))
        )
        found.append(
            "The Docker Compose v2 plugin, 2.3.3 or newer, is needed to run the database "
            f"({found_version}). On Linux install `docker-compose-plugin`; otherwise update "
            "Docker Desktop."
        )
    if system.python_is_store_build:
        found.append(
            f"This is the Microsoft Store build of Python ({system.python_executable}). It "
            "sandboxes file paths, so indexing a folder finds nothing and still reports success. "
            "Install Python from python.org instead."
        )
    if needs_docker and system.virtualization_enabled is False:
        found.append(
            "Hardware virtualization is disabled in firmware. Docker Desktop cannot start "
            "without it; enable VT-x/AMD-V in the BIOS."
        )
    return found


def install_blockers(*, needs_docker: bool) -> list[str]:
    """`blockers` for an install about to start, probing only what those conditions read.

    `probe_system` also reads the GPU (importing torch) and the network through `probe_hardware`,
    which the conditions above never look at, so a preflight run before every install asks only
    the questions it acts on. Never raises.
    """
    total, available = probe_ram()
    docker_installed, docker_running = probe_docker() if needs_docker else (False, False)
    try:
        executable = sys.executable or ""
    except Exception:  # BROAD-CATCH: fail-open
        executable = ""
    system = SystemProbe(
        hardware=HardwareProbe(
            cpu_count=os.cpu_count(),
            gpu=None,
            free_bytes=0,
            internet=False,
            fastembed_available=False,
            sentence_transformers_available=False,
            total_ram_bytes=total,
        ),
        total_ram_bytes=total,
        available_ram_bytes=available,
        docker_installed=docker_installed,
        docker_running=docker_running,
        wsl2_available=None,
        virtualization_enabled=(
            probe_virtualization(docker_running=docker_running)
            if needs_docker and docker_installed
            else None
        ),
        python_executable=executable,
        python_is_store_build=probe_store_python(),
        **_compose_fields(docker_running),
    )
    return blockers(system, needs_docker=needs_docker)
