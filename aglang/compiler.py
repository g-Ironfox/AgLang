"""Compilation pipeline, program bindings and one-shot execution."""
from __future__ import annotations

from typing import Callable, Mapping

from .checker import Checker
from .errors import AgError
from .host import HostModule
from .parser import Parser
from .types import AgType
from python_runtime.runtime_limits import DEFAULT_MEMORY_LIMIT
from python_runtime.vm import AgVM


class AgProgram:
    """Checked AgLang source with backend-dispatched callable functions."""
    def __init__(self, structs, funcs):
        self._structs, self._funcs = structs, funcs

    def create_vm(self, *, memory_limit=8_000_000) -> AgVM:
        return AgVM(self, memory_limit=memory_limit)

    def _resolve(self, name, params, returns):
        function = self._funcs.get(name)
        if function is None or function.body is None:
            raise AgError(f"no AgLang source function {name}")
        types = tuple(ty for ty, _ in function.params)
        if (params is not None and params != types) or (returns is not None and returns != function.returns):
            raise AgError(f"signature mismatch for {name}: expected source signature "
                          f"{function.returns} {name}({', '.join(map(str, types))})")
        return function

    def function(self, name: str, *, params: tuple[AgType, ...] | None = None,
                 returns: AgType | None = None) -> Callable[..., object]:
        """Bind a source function; prefer C and fall back to Python if unavailable."""
        function = self._resolve(name, params, returns)
        checker = Checker(self._structs, self._funcs)
        for ty, _ in function.params: checker.boundary_type(ty)
        checker.boundary_type(function.returns, allow_void=True)

        def invoke(*args):
            from .dispatch import invoke as dispatch
            return dispatch(self, function, args)

        invoke.__name__ = name
        return invoke


def compile(source: str, *, modules: Mapping[str, HostModule] | None = None,
            libraries: Mapping[str, str] | None = None) -> AgProgram:
    """Parse and check source once, without requiring a main function."""
    phase = "lexical"
    parser = checker = None
    try:
        if len(source) > 1_000_000: raise AgError("line 1: source exceeds 1,000,000 characters")
        parser = Parser(source, modules, libraries)
        phase = "syntax"
        structs, funcs = parser.program()
        phase = "static semantic"
        checker = Checker(structs, funcs)
        checker.check()
        return AgProgram(structs, funcs)
    except AgError as exc:
        line = checker.line if checker else parser.t.line if parser else 1
        origin = f"{checker.library}.h: " if checker and checker.library else ""
        raise AgError(f"{phase} error ({origin}near line {line}): {exc}") from None
    except RecursionError:
        raise AgError(f"{phase} resource error: source or value nesting is too deep") from None


def run(source: str, *, modules: Mapping[str, HostModule] | None = None,
        libraries: Mapping[str, str] | None = None) -> int:
    """Execute parameterless int main(), preferring C and falling back to Python."""
    program = compile(source, modules=modules, libraries=libraries)
    if "main" not in program._funcs:
        raise AgError("program must define int main(); use compile().function() for embedding")

    # return function object , mapping AgLang functions ("main") to Python callables
    return program.function("main")()
