"""A stand-in `mutmut` package for the tests of `scripts/mutation_changed.sh`.

The job starts mutmut through `scripts/mutation_run_mutmut.py`, which imports the package and changes
two of its methods. CI's test jobs do not install mutmut, so the stand-in has those two methods and
a `cli` that becomes the fake `mutmut` command the test put on PATH.
"""

from __future__ import annotations

import os
from pathlib import Path

MUTATION_SCRIPTS = (
    "mutation_changed.sh", "mutation_run_mutmut.py", "mutmut_type_filter.py",
    "mutation_code_changes.py",
)

_PACKAGE = {
    "__init__.py": "",
    "__main__.py": (
        "import os\n\n\n"
        "def cli(args, prog_name):\n"
        "    os.execvp(prog_name, [prog_name, *args])\n"
    ),
    "mutation/__init__.py": "",
    "mutation/data.py": "class SourceFileMutationData:\n    def save(self):\n        pass\n",
    "mutation/trampoline.py": "def get_mutant_under_test():\n    return ''\n",
    "runners/__init__.py": "",
    "runners/harness.py": (
        "class PytestRunner:\n    def execute_pytest(self, params, **kwargs):\n        return 0\n"
    ),
}


def add_fake_mutmut_package(directory: Path, env: dict[str, str]) -> None:
    """Write the package under `directory` and make it importable in `env`."""
    for name, source in _PACKAGE.items():
        path = directory / "mutmut" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([str(directory), *([inherited] if inherited else [])])
