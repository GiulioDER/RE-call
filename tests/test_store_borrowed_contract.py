"""Every declaration of `_borrowed` across the store's bases names one return type.

`PgVectorStore` inherits `_borrowed` from `StoreConnectionMixin`, and earlier bases declare it
as a stub for their own type checking. mypy refuses a class whose bases declare one member with
incompatible types, so a mixin that changes the real method's declared type turns the CI types
gate red while every runtime test stays green.
"""

from __future__ import annotations

import ast
import inspect

import recall.store as store_mod


def _borrowed_return_annotations() -> dict[str, str]:
    modules = {
        module
        for cls in store_mod.PgVectorStore.__mro__
        if (module := inspect.getmodule(cls)) is not None and module.__name__.startswith("recall.")
    }
    found: dict[str, str] = {}
    for module in sorted(modules, key=lambda m: m.__name__):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.FunctionDef) and node.name == "_borrowed":
                assert node.returns is not None, f"{module.__name__}._borrowed has no return type"
                returns = node.returns
                if isinstance(returns, ast.Constant) and isinstance(returns.value, str):
                    returns = ast.parse(returns.value, mode="eval").body
                text = ast.unparse(returns)
                found[f"{module.__name__}:{node.lineno}"] = text
    return found


def test_every_borrowed_declaration_names_the_same_return_type() -> None:
    """Red proof: red_proofs.toml#store-borrowed-narrowed-return-type."""
    annotations = _borrowed_return_annotations()
    assert any(site.startswith("recall.store_connection:") for site in annotations)
    assert len(annotations) > 1
    assert len(set(annotations.values())) == 1, annotations
