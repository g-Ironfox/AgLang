"""Expression and statement nodes shared by the compiler and interpreter."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Expr:
    op: str
    value: object = None
    children: list[Expr] | None = None
    line: int = 1
    function_id: int | None = None
    numeric_target: str | None = None
    precision: str | None = None
    binding: tuple | None = None


@dataclass
class Stmt:
    op: str
    value: object = None
    children: list[object] | None = None
    line: int = 1
