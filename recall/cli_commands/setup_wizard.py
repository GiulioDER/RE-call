"""Compatibility entry point for the split install command modules."""

from __future__ import annotations

import argparse
from importlib import import_module
from types import ModuleType
from typing import Any

_MODULES = ("setup_cmd", "wizard_cmd", "uninstall_cmd", "quickstart_cmd")


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    for name in _MODULES[:3]:
        _module(name).register(sub)


def register_quickstart(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _module("quickstart_cmd").register(sub)


def __getattr__(name: str) -> Any:
    for module_name in _MODULES:
        module = _module(module_name)
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _module(name: str) -> ModuleType:
    return import_module(f"{__package__}.{name}")
