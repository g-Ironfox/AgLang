"""Python execution backend for AgLang.

The language frontend remains in :mod:`aglang`; this package owns execution,
VM memory and resource accounting.
"""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "AgRef": ("vm", "AgRef"),
    "AgVM": ("vm", "AgVM"),
    "Interpreter": ("interpreter", "Interpreter"),
}
__all__ = ["AgRef", "AgVM", "Interpreter"]

def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(f".{module_name}", __name__), attribute)
    globals()[name] = value
    return value

def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
