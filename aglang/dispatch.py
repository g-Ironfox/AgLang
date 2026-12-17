"""Select the preferred runtime for high-level AgLang function calls."""
from __future__ import annotations

from python_runtime.vm import AgRef, AgVM
from .errors import AgError


def _contains_python_reference(value):
    if isinstance(value, AgRef):
        return True
    if isinstance(value, dict):
        return any(_contains_python_reference(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_python_reference(item) for item in value)
    return False


def _contains_real_value(node):
    if node is None:
        return False
    if isinstance(node, (tuple, list)):
        return any(_contains_real_value(item) for item in node)
    if getattr(node, "precision", None) in ("float", "double"):
        return True
    binding = getattr(node, "binding", None)
    if binding is not None and binding[1].name in ("float", "double"):
        return True
    children = getattr(node, "children", None)
    if isinstance(children, (tuple, list)):
        return any(_contains_real_value(child) for child in children)
    return _contains_real_value(children)


def _nested_array(ty):
    return ty.name == "Array" and ty.element.name == "Array"


def _needs_python_backend(program):
    # These are verified C backend parity gaps; route before any side effects.
    for candidate in program._funcs.values():
        if candidate.implementation is not None:
            signature = (*[ty for ty, _ in candidate.params], candidate.returns)
            if any(ty.name == "Pointer" or ty.name in program._structs for ty in signature):
                return True
        if candidate.body is None:
            continue
        pending = [candidate.body]
        while pending:
            node = pending.pop()
            if isinstance(node, (tuple, list)):
                pending.extend(node)
                continue
            op = getattr(node, "op", None)
            children = getattr(node, "children", None)
            if op == "call" and any(
                    getattr(argument, "op", None) == "decay" for argument in (children or ())):
                return True
            if op in ("prefix", "postfix") and children and getattr(children[0], "op", None) in (
                    "deref", "pointer_index"):
                return True
            if op in ("cast", "convert") and getattr(node, "value", None) is not None:
                target = node.value
                if (target.name in ("char", "signed char", "short", "unsigned short",
                                    "int", "unsigned int", "long", "unsigned long",
                                    "long long", "unsigned long long") and
                        _contains_real_value(children)):
                    return True
            if op == "decl" and isinstance(getattr(node, "value", None), tuple):
                _, ty = node.value
                if _nested_array(ty):
                    return True
            if isinstance(children, (tuple, list)):
                pending.extend(children)
            elif children is not None:
                pending.append(children)
    return False


def invoke(program, function, args):
    """Prefer C when it can prepare the checked program; otherwise use Python."""
    def invoke_python():
        with AgVM(program) as vm:
            return vm._invoke(function, args)

    # Keep known C parity gaps on Python before execution begins.
    if _needs_python_backend(program) or _contains_python_reference(args):
        return invoke_python()

    try:
        from c_runtime import AgCVM
        vm = AgCVM(program)
    except (AgError, ImportError, OSError):
        return invoke_python()

    try:
        return vm.function(function.name)(*args)
    finally:
        vm.close()
