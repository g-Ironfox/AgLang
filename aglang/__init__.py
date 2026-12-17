"""AgLang language frontend and stable Python API."""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "AgError": ("errors", "AgError"),
    "AgProgram": ("compiler", "AgProgram"),
    "AgRef": ("python_runtime.vm", "AgRef"),
    "AgType": ("types", "AgType"),
    "AgVM": ("python_runtime.vm", "AgVM"),
    "HostFunction": ("host", "HostFunction"),
    "HostModule": ("host", "HostModule"),
    "compile": ("compiler", "compile"),
    "run": ("compiler", "run"),
    # Phase-level imports retained for tools and diagnostics.
    "Expr": ("ast", "Expr"),
    "Stmt": ("ast", "Stmt"),
    "Checker": ("checker", "Checker"),
    "main": ("cli", "main"),
    "Interpreter": ("python_runtime.interpreter", "Interpreter"),
    "Token": ("lexer", "Token"),
    "lex": ("lexer", "lex"),
    "Parser": ("parser", "Parser"),
}

__all__ = [
    "AgError", "AgProgram", "AgRef", "AgType", "AgVM",
    "HostFunction", "HostModule", "compile", "run",
]

def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = import_module(f".{module_name}" if "." not in module_name else module_name, __name__)
    value = getattr(module, attribute)
    globals()[name] = value
    return value

def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
