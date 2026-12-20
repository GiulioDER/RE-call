"""Packaged subjects and templates for off-topic calibration questions."""
from __future__ import annotations

import json
from importlib import resources


# Keep the vocabulary in JSON. The wizard's source and memo corpus globs must not
# index the vocabulary they check for absence (see tests/test_eval_synthetic.py).
_OFFTOPIC_DATA = json.loads(
    (resources.files("recall") / "offtopic_subjects.json").read_text(encoding="utf-8")
)
_OFFTOPIC_SUBJECTS: list[str] = list(_OFFTOPIC_DATA["subjects"])
_OFFTOPIC_TEMPLATES: list[str] = list(_OFFTOPIC_DATA["templates"])
