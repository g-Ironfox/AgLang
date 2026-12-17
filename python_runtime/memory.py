"""Allocation accounting, cell lifetimes and bounded locations."""
from __future__ import annotations

from dataclasses import dataclass

from aglang.errors import AgError


@dataclass(eq=False)
class Cell:
    value: object
    owner: str = "stack"
    units: int = 0
    alive: bool = True

    def release(self):
        self.alive = False
        self.value = None


@dataclass(frozen=True)
class Location:
    cell: Cell
    path: tuple[str | int, ...] = ()

    # Only element locations carry a bound. A row and its elements have
    # independent bounds even though both live in the same storage cell.
    bound: int | None = None

    def remaining(self):
        if not self.cell.alive: raise AgError("dangling pointer dereference")
        return 1 if self.bound is None else self.bound - self.path[-1]

    def offset(self, index, *, arithmetic=False):
        remaining = self.remaining()
        if type(index) is not int: raise AgError("pointer index must be int")
        if not arithmetic and not 0 <= index < remaining:
            raise AgError("pointer index out of range")
        if index == 0: return self
        if self.bound is None: raise AgError("pointer index out of range")
        position = self.path[-1] + index
        if not 0 <= position <= self.bound: raise AgError("pointer index out of range")
        return Location(self.cell, (*self.path[:-1], position), self.bound)

    def distance(self, other):
        self.remaining()
        other.remaining()
        if self == other: return 0
        if (self.cell is not other.cell or self.bound is None or other.bound is None
                or self.path[:-1] != other.path[:-1]):
            raise AgError("pointer operands must refer to the same array")
        return self.path[-1] - other.path[-1]


def storage_units(value):
    """Count typed storage slots, excluding Python container overhead."""
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], dict):
        return sum(storage_units(item) for item in value[1].values())
    if isinstance(value, list):
        return sum(storage_units(item) for item in value)
    return 1


class Memory:
    """Persistent allocations in one VM. Cell identity is never recycled."""
    def __init__(self, limit):
        self.limit = limit
        self.used = 0
        self.cells = set()

    def charge(self, cell, delta):
        if self.used + delta > self.limit: raise AgError("VM memory limit exceeded")
        self.used += delta
        cell.units += delta

    def create(self, value, owner, units):
        cell = Cell(value, owner)
        self.charge(cell, units)
        self.cells.add(cell)
        return cell

    def release(self, cell):
        self.cells.remove(cell)
        self.used -= cell.units
        cell.release()

    def close(self):
        for cell in self.cells: cell.release()
        self.cells.clear()
        self.used = 0
