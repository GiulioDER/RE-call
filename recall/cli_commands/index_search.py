"""Compatibility exports for command handlers moved into focused CLI modules."""
from __future__ import annotations

import sys
import types

from recall.cli_commands import demo_code, erasure, index_cmd, policy, scopes_cmd, search_cmd

_OWNERS = (demo_code, erasure, index_cmd, scopes_cmd, search_cmd, policy)


def register(sub):
    """Compatibility registration; the CLI registers command families directly."""
    index_cmd.register(sub)
    erasure.register(sub)
    search_cmd.register(sub)
    scopes_cmd.register(sub)


def __getattr__(name):
    for owner in _OWNERS:
        if hasattr(owner, name):
            return getattr(owner, name)
    raise AttributeError(name)


class _CompatModule(types.ModuleType):
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for owner in _OWNERS:
            if hasattr(owner, name):
                setattr(owner, name, value)


sys.modules[__name__].__class__ = _CompatModule
