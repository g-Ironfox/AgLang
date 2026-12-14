"""Optional scoped cleanup for Python-owned AgLang allocations."""
from __future__ import annotations

from .errors import AgError
from .vm import AgRef, AgVM


class Arena:
    """Release the remaining allocations together at close or context exit."""

    def __init__(self, vm: AgVM):
        self._vm = vm
        self._refs: list[AgRef] = []
        self._closed = False

    def _ensure_open(self):
        if self._closed:
            raise AgError("arena is closed")
        if self._vm.closed:
            raise AgError("VM is closed")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def alloc(self, ty, count=1) -> AgRef:
        self._ensure_open()
        ref = self._vm.alloc(ty, count)
        self._refs.append(ref)
        return ref

    def array(self, ty, values) -> AgRef:
        self._ensure_open()
        ref = self._vm.array(ty, values)
        self._refs.append(ref)
        return ref

    def close(self):
        self._closed = True
        for ref in reversed(self._refs):
            if ref.valid:
                self._vm.free(ref)
        self._refs.clear()
