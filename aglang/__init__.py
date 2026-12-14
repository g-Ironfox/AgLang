"""AgLang public Python API."""
from __future__ import annotations

from .compiler import AgProgram, compile, run
from .errors import AgError
from .host import HostFunction, HostModule
from .types import AgType
from .vm import AgRef, AgVM

# Existing callers may import individual compiler phases for diagnostics.
from .ast import Expr, Stmt
from .checker import Checker
from .cli import main
from .interpreter import Interpreter
from .lexer import Token, lex
from .parser import Parser


__all__ = [
    "AgError", "AgProgram", "AgRef", "AgType", "AgVM",
    "HostFunction", "HostModule", "compile", "run",
]
