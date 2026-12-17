"""Persistent VM state, Python references and host calls."""
from __future__ import annotations

from dataclasses import dataclass

from aglang.checker import Checker
from aglang.errors import AgError
from .memory import Location, Memory, storage_units
from aglang.types import AgType, writable
from .runtime_limits import DEFAULT_MEMORY_LIMIT


def _type_storage_units(ty, structs):
    if ty.name == "Array":
        return ty.length * _type_storage_units(ty.element, structs)
    if ty.name in structs:
        return sum(_type_storage_units(field, structs) for field in structs[ty.name].values())
    return 1


@dataclass(frozen=True, repr=False, init=False)
class AgRef:
    """A typed view of a VM location. Obtain references from a VM or callback."""
    _vm: AgVM
    _loc: Location
    type: AgType

    def __init__(self):
        raise TypeError("obtain AgRef from a VM or a host callback")

    @classmethod
    def _create(cls, vm, loc, ty):
        ref = object.__new__(cls)
        object.__setattr__(ref, "_vm", vm)
        object.__setattr__(ref, "_loc", loc)
        object.__setattr__(ref, "type", ty)
        return ref

    @property
    def valid(self):
        return not self._vm.closed and self._loc.cell.alive

    def read(self):
        loc = self._vm._location(self)
        ctx = self._vm._context()
        return ctx.host_value(self.type, ctx.load(loc))

    def _require_writable(self):
        if not writable(self.type, self._vm.program._structs): raise AgError("read-only AgRef")

    def write(self, value):
        loc = self._vm._location(self)
        self._require_writable()
        ctx = self._vm._context()
        ctx.store(loc, ctx.language_value(self.type, value, "AgRef.write"))

    def read_cstr(self) -> str:
        if self.type.name != "char": raise AgError("expected char pointer")
        data = self._vm._context().c_bytes(self._vm._location(self))
        try: return data.decode("utf-8")
        except UnicodeError: raise AgError("invalid UTF-8 in character buffer") from None

    def write_cstr(self, text: str) -> int:
        self._require_writable()
        if self.type.name != "char": raise AgError("expected char pointer")
        if type(text) is not str or "\0" in text: raise AgError("expected text without embedded NUL")
        if len(text) >= len(self): raise AgError("character buffer too small")
        try: data = text.encode("utf-8")
        except UnicodeError: raise AgError("invalid UTF-8 text") from None
        if len(data) >= len(self): raise AgError("character buffer too small")
        ctx = self._vm._context()
        for i, byte in enumerate(data + b"\0"):
            ctx.store(self._loc.offset(i), byte)
        return len(data)

    def field(self, name):
        loc = self._vm._location(self)
        fields = self._vm.program._structs.get(self.type.name, {})
        if name not in fields: raise AgError(f"unknown field {name} on {self.type}")
        return AgRef._create(self._vm, Location(loc.cell, (*loc.path, name)), self.type.member(fields[name]))

    def offset(self, index):
        return AgRef._create(self._vm, self._vm._location(self).offset(index), self.type)

    def __len__(self):
        return self._vm._location(self).remaining()

    def __getitem__(self, index):
        return self.offset(index).read()

    def __setitem__(self, index, value):
        self.offset(index).write(value)

    def __iter__(self):
        for index in range(len(self)): yield self[index]


class AgVM:
    """One memory space shared across sequential calls to a checked program."""
    def __init__(self, program, *, memory_limit=DEFAULT_MEMORY_LIMIT):
        if type(memory_limit) is not int or memory_limit < 1:
            raise AgError("memory_limit must be a positive integer")
        self.program = program
        self._memory = Memory(memory_limit)
        self._literals = {}
        self._functions = {f.id: f for f in program._funcs.values()}
        self._active = None
        self._closed = False

    @property
    def closed(self): return self._closed

    def _ensure_open(self):
        if self.closed: raise AgError("VM is closed")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._active is not None: raise AgError("cannot close an executing VM")
        self._memory.close()
        self._literals.clear()
        self._closed = True

    def _context(self):
        self._ensure_open()
        # The evaluator uses AgRef for host calls; load it only at execution time.
        from .interpreter import Interpreter
        return self._active or Interpreter(self)

    def _location(self, ref):
        self._ensure_open()
        if not isinstance(ref, AgRef) or ref._vm is not self:
            raise AgError("expected an AgRef from this VM")
        if not ref.valid: raise AgError("dangling pointer: expired AgRef")
        return ref._loc

    def alloc(self, ty, count=1):
        return self._allocate(ty, count)

    def array(self, ty, values):
        if type(values) is not list: raise AgError("array requires a list")
        return self._allocate(ty, len(values), values)

    def _allocate(self, ty, count, values=None):
        ctx = self._context()
        if isinstance(ty, str): ty = AgType.parse(ty)
        Checker(self.program._structs, self.program._funcs).type_exists(ty)
        if type(count) is not int or count < 1: raise AgError("allocation count must be positive")
        units = count * _type_storage_units(ty, self.program._structs)
        if units > self._memory.limit - self._memory.used: raise AgError("VM memory limit exceeded")
        ctx.allocate(units)
        if values is None:
            data = [ctx.zero_value(ty) for _ in range(count)]
        else:
            data = [ctx.language_value(ty, v, f"array[{i}]") for i, v in enumerate(values)]
        cell = self._memory.create(data, "python",
                                   sum(storage_units(v) for v in data))
        return AgRef._create(self, Location(cell, (0,), count), ty)

    def free(self, ref):
        loc = self._location(ref)
        if loc.cell.owner != "python" or loc.path != (0,):
            raise AgError("vm.free requires a Python-owned base pointer")
        self._memory.release(loc.cell)

    def function(self, name, *, params=None, returns=None):
        self._ensure_open()
        function = self.program._resolve(name, params, returns)

        def invoke(*args):
            return self._invoke(function, args)

        invoke.__name__ = name
        return invoke

    def _invoke(self, function, args):
        self._ensure_open()
        if self._active is not None: raise AgError("VM is already executing")
        name = function.name
        ctx = self._active = self._context()
        try:
            if len(args) != len(function.params):
                raise AgError(f"{name} expects {len(function.params)} arguments")
            values = [ctx.language_value(ty, value, f"{name} argument {param}")
                      for (ty, param), value in zip(function.params, args)]
            return ctx.host_value(function.returns, ctx.call(function.id, values))
        except AgError as exc:
            raise AgError(f"runtime error: {exc}") from None
        except RecursionError:
            raise AgError("runtime resource error: source or value nesting is too deep") from None
        finally:
            self._active = None
