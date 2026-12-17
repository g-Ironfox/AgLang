"""Python SDK for the native AgLang C runtime."""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import struct
import shlex
import sys

import aglang
from aglang.errors import AgError
from aglang.types import AgType, writable
from python_runtime.runtime_limits import DEFAULT_MEMORY_LIMIT, MAX_SINGLE_ALLOCATION, MAX_LOCAL_SLOTS


class _Instruction(ctypes.Structure):
    _fields_ = [("opcode", ctypes.c_int32), ("operand", ctypes.c_int64),
                ("line", ctypes.c_uint32)]


_HostCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
                                 ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64),
                                 ctypes.POINTER(ctypes.c_char), ctypes.c_size_t)


class _Function(ctypes.Structure):
    _fields_ = [("code", ctypes.POINTER(_Instruction)), ("count", ctypes.c_size_t),
                ("local_count", ctypes.c_size_t), ("parameter_count", ctypes.c_size_t),
                ("return_count", ctypes.c_size_t), ("host_callback", ctypes.c_void_p),
                ("name", ctypes.c_char_p)]


class _ExternalBuffer(ctypes.Structure):
    _fields_ = [("argument_index", ctypes.c_size_t),
                ("data", ctypes.POINTER(ctypes.c_int64)),
                ("length", ctypes.c_size_t)]


class _FunctionTypes(dict):
    def __init__(self, values, structs, return_types, parameter_types):
        super().__init__(values)
        self.structs = structs
        self.return_types = return_types
        self.parameter_types = parameter_types


# Keep these values aligned with aglang_c_runtime.h.
PUSH, ADD, SUB, MUL, DIV, MOD = 1, 2, 3, 4, 5, 6
NEG, BITNOT, EQ, NE, LT, LE, GT, GE = 7, 8, 9, 10, 11, 12, 13, 14
RETURN, CHECK_SIGNED, LOAD, STORE, POP, DUP = 15, 16, 17, 18, 19, 20
JUMP, JUMP_IF_FALSE, ZERO = 21, 22, 23
BITAND, BITOR, BITXOR, SHL, SHR, CALL, CHECK_BOOL, BOOL_NOT = 24, 25, 26, 27, 28, 29, 30, 31
CONVERT_UNSIGNED, CHECK_SIGNED_FROM_UNSIGNED, CONVERT_REAL, REAL_TO_BOOL, CONVERT_REAL_TO_INT, ARRAY_LOAD, ARRAY_STORE, CHECK_ARRAY_INDEX = 32, 33, 34, 35, 36, 37, 38, 39
LOCAL_ADDR, LOCAL_INDEX_ADDR, DEREF_LOAD, DEREF_STORE = 40, 41, 42, 43
ALLOC, FREE, PTR_OFFSET, PTR_DIFF, PTR_COMPARE, SCOPE_END_LOCAL, PTR_VIEW, STACK_EXTRACT, DEREF_BLOCK_LOAD, DEREF_BLOCK_STORE, FUEL, ALLOCATION_WORK = 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55

_BINARY = {
    "+": ADD, "-": SUB, "*": MUL, "/": DIV, "%": MOD,
    "==": EQ, "!=": NE, "<": LT, "<=": LE, ">": GT, ">=": GE,
    "&": BITAND, "|": BITOR, "^": BITXOR, "<<": SHL, ">>": SHR,
}
_COMPOUND = {op + "=": opcode for op, opcode in _BINARY.items()
             if op not in ("==", "!=", "<", "<=", ">", ">=")}
_UNARY = {"-": NEG, "~": BITNOT, "!": BOOL_NOT}


def _build_native_library(source, header):
    is_windows = os.name == "nt"
    suffix = ".dll" if is_windows else ".dylib" if sys.platform == "darwin" else ".so"
    compiler_setting = os.environ.get("CC", "gcc")
    compiler = ([compiler_setting] if Path(compiler_setting).is_file()
                else shlex.split(compiler_setting))
    if not compiler:
        raise AgError("CC must name a GCC-compatible C compiler")
    flags = ["-std=c11", "-O2", "-shared"]
    if not is_windows:
        flags.append("-fPIC")
    identity = "\0".join(compiler + flags).encode()
    digest = hashlib.sha256(source.read_bytes() + header.read_bytes() + identity).hexdigest()[:20]
    output = Path(tempfile.gettempdir()) / f"aglang_c_runtime_{digest}{suffix}"
    if not output.exists():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(prefix="aglang_c_runtime_", suffix=suffix,
                                             dir=output.parent, delete=False) as artifact:
                temporary = Path(artifact.name)
            command = compiler + flags + ["-o", str(temporary), str(source)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            try:
                temporary.replace(output)
            except OSError:
                if not output.exists():
                    raise
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            raise AgError(f"cannot build C runtime; set CC to a GCC-compatible compiler: {detail.strip()}") from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return output


def _native_library():
    root = Path(__file__).resolve().parent
    source, header = root / "aglang_c_runtime.c", root / "aglang_c_runtime.h"
    output = _build_native_library(source, header)
    library = ctypes.CDLL(str(output))
    library.ag_execute.argtypes = [ctypes.POINTER(_Function), ctypes.c_size_t,
                                   ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64),
                                   ctypes.c_size_t, ctypes.POINTER(_ExternalBuffer),
                                   ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64),
                                   ctypes.c_char_p, ctypes.c_size_t]
    library.ag_execute.restype = ctypes.c_int
    library.ag_vm_create.argtypes = [ctypes.POINTER(_Function), ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_create.restype = ctypes.c_void_p
    library.ag_vm_execute.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_execute.restype = ctypes.c_int
    library.ag_vm_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_alloc.restype = ctypes.c_int
    library.ag_vm_valid.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    library.ag_vm_valid.restype = ctypes.c_int
    library.ag_vm_offset.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_offset.restype = ctypes.c_int
    library.ag_vm_view.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_view.restype = ctypes.c_int
    library.ag_vm_remaining.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    library.ag_vm_remaining.restype = ctypes.c_size_t
    library.ag_vm_read.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_read.restype = ctypes.c_int
    library.ag_vm_write.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t,
        ctypes.c_int64, ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_write.restype = ctypes.c_int
    library.ag_vm_free.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p, ctypes.c_size_t]
    library.ag_vm_free.restype = ctypes.c_int
    library.ag_vm_destroy.argtypes = [ctypes.c_void_p]
    library.ag_vm_destroy.restype = None
    return library


def _slot_key(depth, name, scopes):
    token = None if depth == 0 else scopes[depth - 1]
    return (id(token) if token is not None else None, name)


_SIGNED_BITS = {"signed char": 8, "short": 16, "int": 32,
                "long": 64, "long long": 64}
_UNSIGNED_BITS = {"char": 8, "unsigned char": 8, "unsigned short": 16, "unsigned int": 32,
                  "unsigned long": 64, "unsigned long long": 64}
_REAL_BITS = {"float": 32, "double": 64}
_NUMERIC_CODE = {**dict(zip(_SIGNED_BITS, range(1, 6))),
                 **dict(zip(_UNSIGNED_BITS, range(6, 12))), "bool": 12,
                 "float": 13, "double": 14}


def _check_supported_type(ty, allow_void=False):
    if (ty.name not in _SIGNED_BITS and ty.name not in _UNSIGNED_BITS
            and ty.name not in _REAL_BITS and ty.name != "bool"
            and not (allow_void and ty.name == "void")):
        raise AgError(f"C runtime currently supports bool and numeric scalar values (got {ty})")


def _struct_field_layout(name, structs):
    fields, offset = {}, 0
    for field_name, field_type in structs[name].items():
        if field_type.name in structs:
            width = sum(item[2] for item in _struct_field_layout(field_type.name, structs).values()) or 1
        elif field_type.name == "Array":
            width = _type_storage_units(field_type, structs)
        else:
            _check_vm_type(field_type, structs)
            width = 1
        fields[field_name] = (offset, field_type, width)
        offset += width
    return fields


def _struct_size(name, structs):
    return sum(item[2] for item in _struct_field_layout(name, structs).values()) or 1


def _type_storage_units(ty, structs):
    if ty.name == "Array":
        if type(ty.length) is not int or ty.length <= 0:
            raise AgError("C runtime requires complete fixed-size arrays")
        return ty.length * _type_storage_units(ty.element, structs)
    if ty.name in structs: return _struct_size(ty.name, structs)
    if ty.name == "Pointer" or ty.name in _SIGNED_BITS or ty.name in _UNSIGNED_BITS or ty.name in _REAL_BITS or ty.name == "bool":
        return 1
    raise AgError(f"C runtime does not support storage type {ty}")


def _check_vm_type(ty, structs, allow_void=False):
    if ty.name == "Pointer":
        if ty.element.name == "void": raise AgError("C runtime does not support void pointers")
        if ty.element.name == "Array": _type_storage_units(ty.element, structs)
        elif ty.element.name == "Pointer": _check_vm_type(ty.element, structs)
        elif ty.element.name in structs: pass  # pointer recursion does not expand the pointed-to object
        else: _check_supported_type(ty.element)
        return
    if ty.name in structs:
        _struct_size(ty.name, structs)
        return
    _check_supported_type(ty, allow_void)


def _check_local_type(ty, structs):
    if ty.name == "Array":
        total = _type_storage_units(ty, structs)
        current = ty
        while current.name == "Array": current = current.element
        if (current.name not in _SIGNED_BITS and current.name not in _UNSIGNED_BITS and
                current.name not in _REAL_BITS and current.name != "bool" and
                current.name != "Pointer" and current.name not in structs):
            raise AgError(f"C runtime does not support array element type {current}")
        if total > MAX_LOCAL_SLOTS: raise AgError("C runtime array storage exceeds local slot limit")
        return total
    if ty.name in structs:
        size = _struct_size(ty.name, structs)
        if size > MAX_LOCAL_SLOTS:
            raise AgError("C runtime structure storage exceeds local slot limit")
        return size
    _check_vm_type(ty, structs)
    return 1


def _struct_field_path(expr, function_types):
    path, base = [], expr
    while base.op == "field":
        path.append(base.value)
        base = base.children[0]
    if base.op == "name" and base.binding is not None:
        current = base.binding[1]
    elif base.op in ("deref", "pointer_index"):
        pointer = _pointer_type(base.children[0], function_types)
        if pointer is None: raise AgError("C runtime cannot resolve structure pointer")
        current = pointer.element
    elif base.op in ("index", "call"):
        current = _ag_expr_type(base, function_types)
        if current is None: raise AgError("C runtime cannot resolve aggregate expression")
    else:
        raise AgError("C runtime supports fields on local or pointed-to structures")
    offset = 0
    for field_name in reversed(path):
        if current.name not in function_types.structs:
            raise AgError(f"C runtime cannot resolve structure field '{field_name}'")
        layout = _struct_field_layout(current.name, function_types.structs)
        if field_name not in layout:
            raise AgError(f"C runtime cannot resolve structure field '{field_name}'")
        field_offset, current, _ = layout[field_name]
        offset += field_offset
    return base, offset, current


def _emit_struct_initializer(initializer, struct_name, base_slot, output,
                             scopes, slots, fixups, function_ids, function_types):
    if initializer.op != "struct_init" or initializer.value != struct_name:
        raise AgError("C runtime supports brace initializers for local structures")
    layout = _struct_field_layout(struct_name, function_types.structs)
    for field_name, value in initializer.children:
        if field_name not in layout:
            raise AgError(f"C runtime cannot resolve structure field '{field_name}'")
        offset, field_type, _ = layout[field_name]
        if field_type.name in function_types.structs:
            _emit_struct_initializer(value, field_type.name, base_slot + offset, output,
                                     scopes, slots, fixups, function_ids, function_types)
        elif field_type.name == "Array":
            _emit_array_initializer(value, field_type, base_slot + offset, 0, output,
                                    scopes, slots, fixups, function_ids, function_types)
        else:
            _emit_expr(value, output, scopes, slots, fixups, function_ids, function_types)
            _emit_type_check(output, field_type.name)
            output.append(_Instruction(STORE, base_slot + offset))
            output.append(_Instruction(POP, 0))


def _emit_struct_value_to_local(value, struct_type, base_slot, output,
                               scopes, slots, fixups, function_ids, function_types):
    struct_name = struct_type.name
    if struct_name not in function_types.structs:
        raise AgError("C runtime expected a local structure value")
    size = _struct_size(struct_name, function_types.structs)
    if value.op == "compound_literal":
        if value.value.name != struct_name:
            raise AgError("C runtime cannot assign a different structure type")
        for offset in range(size):
            output.append(_Instruction(ZERO, base_slot + offset))
        initializer = value.children[0]
        _emit_struct_initializer(initializer, struct_name, base_slot, output,
                                 scopes, slots, fixups, function_ids, function_types)
        return
    if value.op == "struct_init" and value.value == struct_name:
        for offset in range(size):
            output.append(_Instruction(ZERO, base_slot + offset))
        _emit_struct_initializer(value, struct_name, base_slot, output,
                                 scopes, slots, fixups, function_ids, function_types)
        return
    if value.op == "name" and value.binding is not None:
        depth, source_type = value.binding
        if source_type.name != struct_name:
            raise AgError("C runtime cannot assign a different structure type")
        source_slot = slots.get(_slot_key(depth, value.value, scopes))
        if source_slot is None:
            raise AgError(f"C runtime cannot resolve local '{value.value}'")
        for offset in range(size):
            output.append(_Instruction(LOAD, source_slot + offset))
            output.append(_Instruction(STORE, base_slot + offset))
            output.append(_Instruction(POP, 0))
        return
    if value.op == "call":
        _emit_aggregate_stack(value, struct_type, output, scopes, slots,
                              fixups, function_ids, function_types)
        for offset in range(size - 1, -1, -1):
            output.append(_Instruction(STORE, base_slot + offset))
            output.append(_Instruction(POP, 0))
        return
    if value.op in ("deref", "pointer_index", "index", "field"):
        _emit_aggregate_stack(value, struct_type, output, scopes, slots,
                              fixups, function_ids, function_types)
        for offset in range(size - 1, -1, -1):
            output.append(_Instruction(STORE, base_slot + offset))
            output.append(_Instruction(POP, 0))
        return
    raise AgError("C runtime supports local structure copies and compound literals")


def _emit_struct_initializer_stack(initializer, struct_name, output, scopes, slots,
                                  fixups, function_ids, function_types):
    if initializer is None:
        values = {}
    elif initializer.op == "struct_init" and initializer.value == struct_name:
        values = dict(initializer.children)
    else:
        raise AgError("C runtime expects a structure initializer")
    for field_name, field_type in function_types.structs[struct_name].items():
        value = values.get(field_name)
        if field_type.name in function_types.structs:
            _emit_struct_initializer_stack(value, field_type.name, output, scopes, slots,
                                           fixups, function_ids, function_types)
        elif field_type.name == "Array":
            _emit_array_initializer_stack(value, field_type, output, scopes, slots,
                                          fixups, function_ids, function_types)
        elif value is None:
            output.append(_Instruction(PUSH, 0))
        else:
            _emit_expr(value, output, scopes, slots, fixups, function_ids, function_types)
            _emit_type_check(output, field_type.name)


def _emit_array_initializer_stack(initializer, array_type, output, scopes, slots,
                                  fixups, function_ids, function_types):
    entries = initializer.children if initializer is not None and initializer.op == "array_init" else []

    def emit_value(ty, values):
        if ty.name == "Array":
            for index in range(ty.length):
                nested = [(path[1:], value) for path, value in values if path and path[0] == index]
                emit_value(ty.element, nested)
            return
        selected = next((value for path, value in values if not path), None)
        if ty.name in function_types.structs:
            _emit_struct_initializer_stack(selected, ty.name, output, scopes, slots,
                                           fixups, function_ids, function_types)
        elif selected is None:
            output.append(_Instruction(PUSH, 0))
        else:
            _emit_expr(selected, output, scopes, slots, fixups, function_ids, function_types)
            _emit_type_check(output, ty.name)

    emit_value(array_type, entries)


def _emit_aggregate_stack(value, ty, output, scopes, slots, fixups, function_ids, function_types):
    if value.op == "assign" and value.value == "=":
        _emit_expr(value, output, scopes, slots, fixups, function_ids, function_types)
        return
    if ty.name not in function_types.structs:
        _emit_expr(value, output, scopes, slots, fixups, function_ids, function_types)
        return
    size = _struct_size(ty.name, function_types.structs)
    if value.op == "name" and value.binding is not None:
        depth, actual_type = value.binding
        if actual_type.name != ty.name:
            raise AgError("C runtime cannot pass a different structure type")
        base = slots.get(_slot_key(depth, value.value, scopes))
        if base is None: raise AgError(f"C runtime cannot resolve local '{value.value}'")
        for offset in range(size): output.append(_Instruction(LOAD, base + offset))
        return
    if value.op == "compound_literal" and value.value.name == ty.name:
        _emit_struct_initializer_stack(value.children[0], ty.name, output, scopes, slots,
                                       fixups, function_ids, function_types)
        return
    if value.op == "call":
        _emit_expr(value, output, scopes, slots, fixups, function_ids, function_types)
        return
    if value.op in ("deref", "pointer_index", "index", "field"):
        _emit_lvalue_address(value, output, scopes, slots, fixups, function_ids, function_types)
        output.append(_Instruction(DEREF_BLOCK_LOAD, size))
        return
    raise AgError("C runtime supports structure arguments from locals, compound literals, calls, or pointers")


def _array_info(expr, allow_partial=False):
    indices, base_expr = [], expr
    while base_expr.op == "index":
        indices.append(base_expr.children[1])
        base_expr = base_expr.children[0]
    indices.reverse()
    if base_expr.op != "name":
        raise AgError("C runtime supports indexing a local array variable directly")
    depth, array_type = base_expr.binding
    if array_type.name != "Array":
        raise AgError("C runtime indexing requires a local array")
    dimensions, element_type = [], array_type
    while element_type.name == "Array":
        dimensions.append(element_type.length)
        element_type = element_type.element
    if (len(indices) > len(dimensions) or
            (not allow_partial and len(indices) != len(dimensions))):
        raise AgError("C runtime requires a valid array index path")
    return base_expr, tuple(dimensions), element_type, indices


def _emit_flat_index(indices, dimensions, output, scopes, slots, fixups, function_ids, function_types):
    for position, (index_expr, dimension) in enumerate(zip(indices, dimensions)):
        _emit_expr(index_expr, output, scopes, slots, fixups, function_ids, function_types)
        output.append(_Instruction(CHECK_ARRAY_INDEX, dimension))
        if position == 0 and len(dimensions) > 1:
            stride = 1
            for remaining in dimensions[1:]: stride *= remaining
            output.append(_Instruction(PUSH, stride))
            output.append(_Instruction(MUL, 0))
        elif position > 0:
            output.append(_Instruction(ADD, 0))

def _packed_array(base, length):
    return (base << 32) | length


def _emit_type_check(output, name):
    if name == "bool": output.append(_Instruction(CHECK_BOOL, 0))
    elif name in _SIGNED_BITS: output.append(_Instruction(CHECK_SIGNED, _SIGNED_BITS[name]))
    elif name in _UNSIGNED_BITS: output.append(_Instruction(CONVERT_UNSIGNED, _UNSIGNED_BITS[name]))
    elif name in _REAL_BITS or name == "Pointer": pass  # opaque pointer tokens share the 64-bit slot
    else: raise AgError(f"C runtime does not support type {name}")


def _float_to_i64(value, kind="double"):
    value = float(value)
    if kind == "float":
        value = struct.unpack("f", struct.pack("f", value))[0]
    return struct.unpack("q", struct.pack("d", value))[0]


def _i64_to_float(value):
    return struct.unpack("d", struct.pack("q", value))[0]


def _pack_local_address(owner, data_offset, length):
    if any(value < 0 or value >= (1 << 14) for value in (owner, data_offset, length)):
        raise AgError("C runtime local address exceeds encoding limits")
    return owner | (data_offset << 14) | (length << 28)


def _struct_expr_type(expr, function_types):
    path, base = [], expr
    while base.op == "field":
        path.append(base.value)
        base = base.children[0]
    if base.op == "name" and base.binding is not None:
        current = base.binding[1]
    elif base.op in ("deref", "pointer_index"):
        pointer = _pointer_type(base.children[0], function_types)
        if pointer is None: raise AgError("C runtime cannot resolve structure pointer")
        current = pointer.element
    elif base.op in ("index", "call"):
        current = _ag_expr_type(base, function_types)
        if current is None: raise AgError("C runtime cannot resolve aggregate expression")
    else:
        raise AgError("C runtime supports fields on local or pointed-to structures")
    for field_name in reversed(path):
        layout = _struct_field_layout(current.name, function_types.structs)
        if field_name not in layout:
            raise AgError(f"C runtime cannot resolve structure field '{field_name}'")
        current = layout[field_name][1]
    return current


def _ag_expr_type(expr, function_types):
    if expr.op == "name": return expr.binding[1]
    if expr.op in ("convert", "cast"): return expr.value
    if expr.op == "call": return function_types.return_types.get(expr.function_id)
    if expr.op == "decay":
        array_type = _ag_expr_type(expr.children[0], function_types)
        return AgType("Pointer", array_type.element) if array_type is not None and array_type.name == "Array" else None
    if expr.op == "address":
        pointer = _pointer_type(expr, function_types)
        return pointer
    if expr.op in ("deref", "pointer_index"):
        pointer = _pointer_type(expr.children[0], function_types)
        return pointer.element if pointer is not None else None
    if expr.op == "index":
        return _ag_expr_type(expr.children[0], function_types).element
    if expr.op == "field": return _struct_expr_type(expr, function_types)
    if expr.op == "binary":
        pointer = _pointer_type(expr, function_types)
        if pointer is not None: return pointer
        if expr.precision is not None: return AgType(expr.precision)
    if expr.op == "conditional":
        return _ag_expr_type(expr.children[1], function_types) or _ag_expr_type(expr.children[2], function_types)
    return None


def _is_local_array_index(expr):
    base = expr
    while base.op == "index": base = base.children[0]
    return base.op == "name" and base.binding is not None and base.binding[1].name == "Array"


def _pointer_type(expr, function_types):
    if expr.op == "name":
        ty = expr.binding[1]
        return ty if ty.name == "Pointer" else None
    if expr.op in ("convert", "cast"):
        return expr.value if expr.value.name == "Pointer" else _pointer_type(expr.children[0], function_types)
    if expr.op == "call":
        ty = function_types.return_types.get(expr.function_id)
        return ty if ty is not None and ty.name == "Pointer" else None
    if expr.op == "conditional":
        return (_pointer_type(expr.children[1], function_types) or
                _pointer_type(expr.children[2], function_types))
    if expr.op == "binary":
        left = _pointer_type(expr.children[0], function_types)
        right = _pointer_type(expr.children[1], function_types)
        if expr.value == "+" and (left is None) != (right is None): return left or right
        if expr.value == "-" and left is not None and right is None: return left
    if expr.op in ("deref", "pointer_index"):
        base = _pointer_type(expr.children[0], function_types)
        return base.element if base is not None and base.element.name == "Pointer" else None
    if expr.op == "index":
        value_type = _ag_expr_type(expr, function_types)
        return value_type if value_type is not None and value_type.name == "Pointer" else None
    if expr.op in ("prefix", "postfix"):
        return _pointer_type(expr.children[0], function_types)
    if expr.op == "field":
        ty = _struct_expr_type(expr, function_types)
        return ty if ty.name == "Pointer" else None
    if expr.op == "decay":
        array_type = _ag_expr_type(expr.children[0], function_types)
        return AgType("Pointer", array_type.element) if array_type is not None and array_type.name == "Array" else None
    if expr.op == "address":
        target = expr.children[0]
        if target.op in ("deref", "pointer_index"):
            return _pointer_type(target.children[0], function_types)
        if target.op == "name": return AgType("Pointer", target.binding[1])
        if target.op == "field":
            return AgType("Pointer", _struct_expr_type(target, function_types))
        if target.op == "index":
            array_type = _ag_expr_type(target.children[0], function_types)
            if array_type is not None and array_type.name == "Array":
                return AgType("Pointer", array_type.element)
    return None


def _emit_lvalue_address(expr, output, scopes, slots, fixups, function_ids, function_types):
    if expr.op == "name":
        depth, ty = expr.binding
        base = slots.get(_slot_key(depth, expr.value, scopes))
        if base is None: raise AgError(f"C runtime cannot resolve local '{expr.value}'")
        size = _type_storage_units(ty, function_types.structs)
        output.append(_Instruction(LOCAL_ADDR, _pack_local_address(base, 0, size)))
        return ty
    if expr.op == "field":
        root, offset, ty = _struct_field_path(expr, function_types)
        size = _type_storage_units(ty, function_types.structs)
        if root.op == "name":
            depth = root.binding[0]
            owner = slots.get(_slot_key(depth, root.value, scopes))
            output.append(_Instruction(LOCAL_ADDR, _pack_local_address(owner, offset, size)))
        else:
            _emit_lvalue_address(root, output, scopes, slots, fixups, function_ids, function_types)
            view_operand = (offset << 32) | size
            output.append(_Instruction(PTR_VIEW, view_operand))
        return ty
    if expr.op == "index":
        if _is_local_array_index(expr):
            base_expr, dimensions, element_type, indices = _array_info(expr, allow_partial=True)
            depth, _ = base_expr.binding
            base_slot = slots.get(_slot_key(depth, base_expr.value, scopes))
            total = 1
            for dimension in dimensions: total *= dimension
            addressed_type = base_expr.binding[1]
            for _ in indices: addressed_type = addressed_type.element
            leaf_units = _type_storage_units(element_type, function_types.structs)
            total *= leaf_units
            _emit_flat_index(indices, dimensions, output, scopes, slots, fixups, function_ids, function_types)
            if leaf_units != 1:
                output.append(_Instruction(PUSH, leaf_units))
                output.append(_Instruction(MUL, 0))
            output.append(_Instruction(LOCAL_INDEX_ADDR, _packed_array(base_slot, total)))
            return addressed_type
        array_type = _ag_expr_type(expr.children[0], function_types)
        if array_type is None or array_type.name != "Array":
            raise AgError("C runtime cannot resolve indexed array type")
        _emit_lvalue_address(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
        output.append(_Instruction(CHECK_ARRAY_INDEX, array_type.length))
        stride = _type_storage_units(array_type.element, function_types.structs)
        output.append(_Instruction(PTR_OFFSET, stride << 2))
        return array_type.element
    if expr.op == "pointer_index":
        pointer_type = _pointer_type(expr.children[0], function_types)
        if pointer_type is None: raise AgError("C runtime cannot determine pointer element type")
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
        stride = _type_storage_units(pointer_type.element, function_types.structs)
        output.append(_Instruction(PTR_OFFSET, (stride << 2)))
        return pointer_type.element
    if expr.op == "deref":
        pointer_type = _pointer_type(expr.children[0], function_types)
        if pointer_type is None: raise AgError("C runtime cannot determine pointer element type")
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        return pointer_type.element
    raise AgError("C runtime does not support taking this address")


def _expr_type(expr, function_types):
    if expr.op == "literal": return expr.precision or ("bool" if type(expr.value) is bool else "int")
    if expr.op == "name": return expr.binding[1].name
    if expr.op == "field":
        try: return _struct_expr_type(expr, function_types).name
        except AgError: return expr.precision
    if expr.op in ("convert", "cast"): return expr.value.name
    if expr.op == "call": return function_types.get(expr.function_id)
    if expr.op in ("prefix", "postfix"): return _expr_type(expr.children[0], function_types)
    return expr.precision


def _as_i64_bits(value):
    value &= (1 << 64) - 1
    return value if value < (1 << 63) else value - (1 << 64)


def _unsigned_operand(expr, function_types):
    if expr.op in ("convert", "cast") and getattr(expr.value, "name", None) in _UNSIGNED_BITS:
        return True
    if expr.op == "name" and expr.binding and expr.binding[1].name in _UNSIGNED_BITS:
        return True
    if expr.op == "call" and expr.function_id in function_types:
        return function_types[expr.function_id] in _UNSIGNED_BITS
    return expr.precision in _UNSIGNED_BITS


def _emit_expr(expr, output, scopes, slots, fixups, function_ids, function_types):
    if expr.op == "literal" and type(expr.value) is float:
        output.append(_Instruction(PUSH, _float_to_i64(expr.value)))
        return
    if expr.op == "literal" and type(expr.value) in (int, bool):
        output.append(_Instruction(PUSH, _as_i64_bits(int(expr.value))))
        if expr.precision in _SIGNED_BITS or expr.precision in _UNSIGNED_BITS:
            _emit_type_check(output, expr.precision)
        return
    if expr.op == "null":
        output.append(_Instruction(PUSH, 0))
        return
    if expr.op == "decay":
        base = expr.children[0]
        array_type = _ag_expr_type(base, function_types)
        if array_type is None or array_type.name != "Array":
            raise AgError("C runtime only decays fixed-size arrays")
        _emit_lvalue_address(base, output, scopes, slots, fixups, function_ids, function_types)
        return
    if expr.op == "address":
        _emit_lvalue_address(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        return
    if expr.op == "alloc":
        size = _type_storage_units(expr.value, function_types.structs)
        if size > MAX_SINGLE_ALLOCATION: raise AgError("C runtime allocation exceeds 1000000 elements")
        output.append(_Instruction(ALLOC, size))
        return
    if expr.op == "free":
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        output.append(_Instruction(FREE, 0))
        return
    if expr.op in ("deref", "pointer_index"):
        if expr.op == "deref":
            pointer_expr = expr.children[0]
            _emit_expr(pointer_expr, output, scopes, slots, fixups, function_ids, function_types)
        else:
            pointer_type = _pointer_type(expr.children[0], function_types)
            if pointer_type is None: raise AgError("C runtime cannot determine pointer element type")
            _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
            _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            stride = _type_storage_units(pointer_type.element, function_types.structs)
            output.append(_Instruction(PTR_OFFSET, stride << 2))
        result_type = _pointer_type(expr.children[0], function_types)
        if result_type is not None and (result_type.element.name in function_types.structs or
                                        result_type.element.name == "Array"):
            raise AgError("C runtime cannot load aggregate values through pointers")
        output.append(_Instruction(DEREF_LOAD, 0))
        return
    if expr.op == "name":
        depth, ty = expr.binding
        _check_vm_type(ty, function_types.structs)
        slot = slots.get(_slot_key(depth, expr.value, scopes))
        if slot is None: raise AgError(f"C runtime cannot resolve local '{expr.value}'")
        output.append(_Instruction(LOAD, slot))
        return
    if expr.op in ("convert", "cast"):
        if expr.value.name == "bool":
            source_name = _expr_type(expr.children[0], function_types)
            _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
            output.append(_Instruction(REAL_TO_BOOL if source_name in _REAL_BITS else CHECK_BOOL, 0))
            return
        if expr.value.name == "Pointer":
            _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
            return
        _check_supported_type(expr.value)
        source_name = _expr_type(expr.children[0], function_types)
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        if expr.value.name in _REAL_BITS:
            if source_name not in _NUMERIC_CODE:
                raise AgError(f"C runtime cannot convert {source_name} to {expr.value.name}")
            operand = _NUMERIC_CODE[source_name] * 100 + _NUMERIC_CODE[expr.value.name]
            output.append(_Instruction(CONVERT_REAL, operand))
        elif source_name in _REAL_BITS:
            target_code = _NUMERIC_CODE.get(expr.value.name)
            if target_code is None or target_code > 11:
                raise AgError(f"C runtime cannot convert {source_name} to {expr.value.name}")
            output.append(_Instruction(CONVERT_REAL_TO_INT, target_code))
            if expr.value.name in _SIGNED_BITS:
                output.append(_Instruction(CHECK_SIGNED, _SIGNED_BITS[expr.value.name]))
        elif expr.value.name in _SIGNED_BITS and _unsigned_operand(expr.children[0], function_types):
            output.append(_Instruction(CHECK_SIGNED_FROM_UNSIGNED, _SIGNED_BITS[expr.value.name]))
        else:
            _emit_type_check(output, expr.value.name)
        return
    if expr.op == "binary" and expr.value in ("&&", "||"):
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        first = len(output); output.append(_Instruction(JUMP_IF_FALSE, 0))
        if expr.value == "&&":
            _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            output.append(_Instruction(REAL_TO_BOOL if _expr_type(expr.children[1], function_types) in _REAL_BITS else CHECK_BOOL, 0))
            end = len(output); output.append(_Instruction(JUMP, 0))
            output[first].operand = len(output)
            output.append(_Instruction(PUSH, 0))
            output[end].operand = len(output)
        else:
            output.append(_Instruction(PUSH, 1))
            end = len(output); output.append(_Instruction(JUMP, 0))
            output[first].operand = len(output)
            _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            output.append(_Instruction(REAL_TO_BOOL if _expr_type(expr.children[1], function_types) in _REAL_BITS else CHECK_BOOL, 0))
            output[end].operand = len(output)
        return
    if expr.op == "binary" and expr.value in _BINARY:
        left_pointer = _pointer_type(expr.children[0], function_types)
        right_pointer = _pointer_type(expr.children[1], function_types)
        if left_pointer is not None or right_pointer is not None:
            _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
            _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            if expr.value in ("+", "-") and (left_pointer is not None) != (right_pointer is not None):
                pointer_type = left_pointer or right_pointer
                stride = _type_storage_units(pointer_type.element, function_types.structs)
                mode = 1 if expr.value == "-" and left_pointer is not None else 2 if right_pointer is not None else 0
                output.append(_Instruction(PTR_OFFSET, (stride << 2) | mode))
            elif expr.value == "-" and left_pointer is not None and right_pointer is not None:
                stride = _type_storage_units(left_pointer.element, function_types.structs)
                output.append(_Instruction(PTR_DIFF, stride))
            elif expr.value in ("==", "!=", "<", "<=", ">", ">="):
                output.append(_Instruction(PTR_COMPARE, _BINARY[expr.value]))
            else:
                raise AgError(f"C runtime does not support pointer operator '{expr.value}'")
            return
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
        opcode_operand = (400 if expr.precision == "float" else 500 if expr.precision == "double" else
                          100 + _UNSIGNED_BITS[expr.precision]
                          if expr.precision in _UNSIGNED_BITS else
                          300 + _SIGNED_BITS[expr.precision]
                          if expr.value in ("<<", ">>") and expr.precision in _SIGNED_BITS else 0)
        if expr.value in ("==", "!=", "<", "<=", ">", ">="):
            operand_types = [_expr_type(child, function_types) for child in expr.children]
            if any(name in _REAL_BITS for name in operand_types):
                opcode_operand = 400 if "float" in operand_types and "double" not in operand_types else 500
            elif any(_unsigned_operand(child, function_types) for child in expr.children):
                opcode_operand = 200
        output.append(_Instruction(_BINARY[expr.value], opcode_operand))
        if expr.precision in _SIGNED_BITS or expr.precision in _UNSIGNED_BITS:
            _emit_type_check(output, expr.precision)
        return
    if expr.op == "unary" and expr.value in _UNARY:
        operand_type = _expr_type(expr.children[0], function_types)
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        opcode_operand = (400 if operand_type == "float" else 500 if operand_type == "double" else
                          100 + _UNSIGNED_BITS[operand_type]
                          if operand_type in _UNSIGNED_BITS else 0)
        output.append(_Instruction(_UNARY[expr.value], opcode_operand))
        if operand_type in _SIGNED_BITS or operand_type in _UNSIGNED_BITS:
            _emit_type_check(output, operand_type)
        return
    if expr.op == "assign":
        target = expr.children[0]
        aggregate_type = _ag_expr_type(target, function_types)
        if (expr.value == "=" and aggregate_type is not None and
                aggregate_type.name in function_types.structs):
            size = _struct_size(aggregate_type.name, function_types.structs)
            _emit_lvalue_address(target, output, scopes, slots, fixups,
                                 function_ids, function_types)
            # Keep the computed destination so the stored aggregate can also
            # become the value of this assignment expression.
            output.append(_Instruction(DUP, 0))
            _emit_aggregate_stack(expr.children[1], aggregate_type, output,
                                  scopes, slots, fixups, function_ids,
                                  function_types)
            output.append(_Instruction(DEREF_BLOCK_STORE, size))
            output.append(_Instruction(DEREF_BLOCK_LOAD, size))
            return
        if (target.op in ("deref", "pointer_index", "field") or
                (target.op == "index" and not _is_local_array_index(target))):
            ty = _emit_lvalue_address(target, output, scopes, slots, fixups, function_ids, function_types)
            if expr.value == "=":
                _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            elif expr.value in _COMPOUND and ty.name != "Pointer":
                output.append(_Instruction(DUP, 0))
                output.append(_Instruction(DEREF_LOAD, 0))
                _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
                operand = (400 if expr.precision == "float" else 500 if expr.precision == "double" else
                           100 + _UNSIGNED_BITS[expr.precision] if expr.precision in _UNSIGNED_BITS else 0)
                output.append(_Instruction(_COMPOUND[expr.value], operand))
            elif expr.value in _COMPOUND and ty.name == "Pointer" and expr.value in ("+=", "-="):
                output.append(_Instruction(DUP, 0)); output.append(_Instruction(DEREF_LOAD, 0))
                _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
                stride = _type_storage_units(ty.element, function_types.structs)
                mode = 1 if expr.value == "-=" else 0
                output.append(_Instruction(PTR_OFFSET, (stride << 2) | mode))
            else:
                raise AgError(f"C runtime does not support pointer assignment '{expr.value}'")
            _emit_type_check(output, ty.name)
            output.append(_Instruction(DEREF_STORE, 0))
            return
        if target.op == "index" and _is_local_array_index(target):
            base_expr, dimensions, element_type, indices = _array_info(target)
            depth, _ = base_expr.binding
            base_slot = slots.get(_slot_key(depth, base_expr.value, scopes))
            if base_slot is None: raise AgError(f"C runtime cannot resolve local array '{base_expr.value}'")
            total = 1
            for dimension in dimensions: total *= dimension
            _emit_flat_index(indices, dimensions, output, scopes, slots, fixups, function_ids, function_types)
            if expr.value == "=":
                _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            elif expr.value in _COMPOUND:
                output.append(_Instruction(DUP, 0))
                output.append(_Instruction(ARRAY_LOAD, _packed_array(base_slot, total)))
                _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
                operand = (400 if expr.precision == "float" else 500 if expr.precision == "double" else
                           100 + _UNSIGNED_BITS[expr.precision] if expr.precision in _UNSIGNED_BITS else 0)
                output.append(_Instruction(_COMPOUND[expr.value], operand))
            else:
                raise AgError(f"C runtime does not support array assignment '{expr.value}'")
            _emit_type_check(output, element_type.name)
            output.append(_Instruction(ARRAY_STORE, _packed_array(base_slot, total)))
            return
        if target.op == "name":
            depth, ty = target.binding
            _check_vm_type(ty, function_types.structs)
            slot = slots.get(_slot_key(depth, target.value, scopes))
            if slot is None: raise AgError(f"C runtime cannot resolve local '{target.value}'")
        else:
            raise AgError("C runtime only assigns local variables and scalar structure fields")
        if expr.value == "=":
            _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
        elif ty.name == "Pointer" and expr.value in ("+=", "-="):
            output.append(_Instruction(LOAD, slot))
            _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            stride = _type_storage_units(ty.element, function_types.structs)
            mode = 1 if expr.value == "-=" else 0
            output.append(_Instruction(PTR_OFFSET, (stride << 2) | mode))
        elif expr.value in _COMPOUND:
            output.append(_Instruction(LOAD, slot))
            _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
            opcode_operand = (400 if ty.name == "float" else 500 if ty.name == "double" else
                              100 + _UNSIGNED_BITS[expr.precision]
                              if expr.precision in _UNSIGNED_BITS else 0)
            output.append(_Instruction(_COMPOUND[expr.value], opcode_operand))
            _emit_type_check(output, ty.name)
        else:
            raise AgError(f"C runtime does not support assignment '{expr.value}'")
        _emit_type_check(output, ty.name)
        output.append(_Instruction(STORE, slot))
        return
    if expr.op in ("prefix", "postfix") and expr.value in ("++", "--"):
        target = expr.children[0]
        indirect = target.op in ("deref", "pointer_index", "field") or (target.op == "index" and not _is_local_array_index(target))
        if indirect:
            ty = _emit_lvalue_address(target, output, scopes, slots, fixups, function_ids, function_types)
            output.append(_Instruction(DUP, 0))
            output.append(_Instruction(DEREF_LOAD, 0))
        elif target.op == "name":
            depth, ty = target.binding
            _check_vm_type(ty, function_types.structs)
            slot = slots.get(_slot_key(depth, target.value, scopes))
            if slot is None: raise AgError(f"C runtime cannot resolve local '{target.value}'")
            output.append(_Instruction(LOAD, slot))
        else:
            raise AgError("C runtime only updates local variables, pointer targets, and scalar structure fields")
        if expr.op == "postfix": output.append(_Instruction(DUP, 0))
        if ty.name == "Pointer":
            output.append(_Instruction(PUSH, 1))
            stride = _type_storage_units(ty.element, function_types.structs)
            mode = 1 if expr.value == "--" else 0
            output.append(_Instruction(PTR_OFFSET, (stride << 2) | mode))
        else:
            output.append(_Instruction(PUSH, _float_to_i64(1.0, ty.name) if ty.name in _REAL_BITS else 1))
            opcode_operand = (400 if ty.name == "float" else 500 if ty.name == "double" else
                              100 + _UNSIGNED_BITS[expr.precision]
                              if expr.precision in _UNSIGNED_BITS else 0)
            output.append(_Instruction(ADD if expr.value == "++" else SUB, opcode_operand))
            _emit_type_check(output, ty.name)
        if indirect:
            output.append(_Instruction(DEREF_STORE, 1 if expr.op == "postfix" else 0))
        elif target.op == "field":
            output.append(_Instruction(STORE, slot))
        else:
            output.append(_Instruction(STORE, slot))
        if expr.op == "postfix": output.append(_Instruction(POP, 0))
        return
    if expr.op == "field":
        root, offset, field_type = _struct_field_path(expr, function_types)
        if field_type.name in function_types.structs or field_type.name == "Array":
            raise AgError("C runtime cannot load aggregate field values")
        if root.op == "call":
            root_type = _ag_expr_type(root, function_types)
            count = _struct_size(root_type.name, function_types.structs)
            if count >= (1 << 32) or offset >= (1 << 32):
                raise AgError("C runtime aggregate field path exceeds encoding limits")
            _emit_expr(root, output, scopes, slots, fixups, function_ids, function_types)
            output.append(_Instruction(STACK_EXTRACT, (count << 32) | offset))
        else:
            _emit_lvalue_address(expr, output, scopes, slots, fixups, function_ids, function_types)
            output.append(_Instruction(DEREF_LOAD, 0))
        return
    if expr.op == "index" and not _is_local_array_index(expr):
        element_type = _emit_lvalue_address(expr, output, scopes, slots, fixups, function_ids, function_types)
        if element_type.name in function_types.structs or element_type.name == "Array":
            raise AgError("C runtime cannot load aggregate array values")
        output.append(_Instruction(DEREF_LOAD, 0))
        return
    if expr.op == "index":
        base_expr, dimensions, _, indices = _array_info(expr)
        depth, _ = base_expr.binding
        base_slot = slots.get(_slot_key(depth, base_expr.value, scopes))
        if base_slot is None: raise AgError(f"C runtime cannot resolve local array '{base_expr.value}'")
        total = 1
        for dimension in dimensions: total *= dimension
        _emit_flat_index(indices, dimensions, output, scopes, slots, fixups, function_ids, function_types)
        output.append(_Instruction(ARRAY_LOAD, _packed_array(base_slot, total)))
        return
    if expr.op == "call":
        if expr.function_id not in function_ids:
            raise AgError("C runtime cannot call a host or unavailable function")
        target = function_ids[expr.function_id]
        parameter_types = function_types.parameter_types[expr.function_id]
        for child, parameter_type in zip(expr.children, parameter_types):
            if parameter_type.name in function_types.structs:
                _emit_aggregate_stack(child, parameter_type, output, scopes, slots,
                                      fixups, function_ids, function_types)
            else:
                _emit_expr(child, output, scopes, slots, fixups, function_ids, function_types)
        output.append(_Instruction(CALL, target))
        return
    if expr.op == "conditional":
        _emit_expr(expr.children[0], output, scopes, slots, fixups, function_ids, function_types)
        branch = len(output); output.append(_Instruction(JUMP_IF_FALSE, 0))
        _emit_expr(expr.children[1], output, scopes, slots, fixups, function_ids, function_types)
        end = len(output); output.append(_Instruction(JUMP, 0))
        output[branch].operand = len(output)
        _emit_expr(expr.children[2], output, scopes, slots, fixups, function_ids, function_types)
        output[end].operand = len(output)
        return
    raise AgError(f"C runtime does not support expression '{expr.op}'")


def _emit_array_initializer(initializer, ty, base_slot, base_offset, output, scopes, slots, fixups, function_ids, function_types):
    if initializer.op != "array_init" or ty.name != "Array":
        raise AgError("C runtime supports brace initializers for fixed-size arrays")
    dimensions, element_type = [], ty
    while element_type.name == "Array":
        dimensions.append(element_type.length)
        element_type = element_type.element
    leaf_units = _type_storage_units(element_type, function_types.structs)
    for path, item in initializer.children:
        if not path or len(path) > len(dimensions):
            raise AgError("C runtime encountered an invalid array initializer path")
        offset = 0
        for position, (index, dimension) in enumerate(zip(path, dimensions)):
            if index < 0 or index >= dimension:
                raise AgError("C runtime encountered an out-of-range initializer")
            stride = 1
            for trailing_dimension in dimensions[position + 1:]: stride *= trailing_dimension
            offset += index * stride
        target_type = ty
        for _ in path: target_type = target_type.element
        target_offset = base_offset + offset * leaf_units
        if target_type.name == "Array":
            _emit_array_initializer(item, target_type, base_slot, target_offset,
                                    output, scopes, slots, fixups, function_ids, function_types)
        elif element_type.name in function_types.structs:
            _emit_struct_initializer(item, element_type.name, base_slot + target_offset, output,
                                     scopes, slots, fixups, function_ids, function_types)
        else:
            _emit_expr(item, output, scopes, slots, fixups, function_ids, function_types)
            _emit_type_check(output, element_type.name)
            output.append(_Instruction(STORE, base_slot + target_offset))
            output.append(_Instruction(POP, 0))


def _translate(function, function_ids, function_types, structs):
    code = function.code
    slots, slot_sizes, slots_by_scope = {}, {}, {}
    next_slot = 0
    for ty, name in function.params:
        if ty.name == "Array":
            raise AgError("C runtime does not support array parameters")
        _check_vm_type(ty, structs)
        width = _type_storage_units(ty, structs) if ty.name in structs else 1
        slots[(None, name)] = next_slot
        slot_sizes[(None, name)] = width
        next_slot += width
    for ins in code:
        if ins.op != "decl": continue
        name, ty = ins.value
        size = _check_local_type(ty, structs)
        depth = len(ins.scopes)
        key = _slot_key(depth, name, ins.scopes)
        if key not in slots:
            slots[key] = next_slot
            slot_sizes[key] = size
            next_slot += size
            token_key = key[0]
            slots_by_scope.setdefault(token_key, []).append(key)
    if next_slot > MAX_LOCAL_SLOTS: raise AgError("C runtime local limit exceeded")

    switch_count = sum(ins.op == "switch" for ins in code)
    if next_slot + switch_count > MAX_LOCAL_SLOTS:
        raise AgError("C runtime local limit exceeded")
    switch_slots = iter(range(next_slot, next_slot + switch_count))
    output, before, fixups = [], {}, []
    top_scope = slots_by_scope.get(None, ())
    for key in top_scope:
        for offset in range(slot_sizes[key]): output.append(_Instruction(ZERO, slots[key] + offset))
    active_scopes = ()

    for pc, ins in enumerate(code):
        # Branches target the scope-entry reset too, including case/goto labels.
        before[pc] = len(output)
        output.append(_Instruction(FUEL, 1))
        output[-1].line = ins.line
        instruction_start = len(output)
        common = 0
        for old, new in zip(active_scopes, ins.scopes):
            if old is not new: break
            common += 1
        for token in active_scopes[common:]:
            for key in slots_by_scope.get(id(token), ()):
                output.append(_Instruction(SCOPE_END_LOCAL, slots[key]))
        for token in ins.scopes[common:]:
            for key in slots_by_scope.get(id(token), ()):
                for offset in range(slot_sizes[key]):
                    output.append(_Instruction(ZERO, slots[key] + offset))
        active_scopes = ins.scopes

        if ins.op == "decl":
            name, declared_type = ins.value
            key = _slot_key(len(ins.scopes), name, ins.scopes)
            slot = slots[key]
            if declared_type.name == "Array" or declared_type.name in structs:
                output.append(_Instruction(ALLOCATION_WORK,
                    _type_storage_units(declared_type, structs)))
            if declared_type.name == "Array":
                if ins.expr is not None and ins.expr.op != "zero":
                    _emit_array_initializer(ins.expr, declared_type, slot, 0, output,
                                            ins.scopes, slots, fixups, function_ids, function_types)
            elif declared_type.name in structs:
                if ins.expr is not None and ins.expr.op != "zero":
                    _emit_struct_value_to_local(ins.expr, declared_type, slot, output,
                                                ins.scopes, slots, fixups, function_ids, function_types)
            else:
                if ins.expr is None: output.append(_Instruction(PUSH, 0))
                else: _emit_expr(ins.expr, output, ins.scopes, slots, fixups, function_ids, function_types)
                _emit_type_check(output, declared_type.name)
                output.append(_Instruction(STORE, slot)); output.append(_Instruction(POP, 0))
        elif ins.op == "expr":
            expression = ins.expr
            if (expression.op == "assign" and expression.value == "=" and
                    expression.children[0].op == "name" and expression.children[0].binding is not None and
                    expression.children[0].binding[1].name in structs):
                target = expression.children[0]
                depth, struct_type = target.binding
                target_slot = slots.get(_slot_key(depth, target.value, ins.scopes))
                if target_slot is None:
                    raise AgError(f"C runtime cannot resolve local '{target.value}'")
                _emit_struct_value_to_local(expression.children[1], struct_type, target_slot, output,
                                            ins.scopes, slots, fixups, function_ids, function_types)
            elif (expression.op == "assign" and expression.value == "=" and
                  expression.children[0].op in ("deref", "pointer_index", "index", "field")):
                target = expression.children[0]
                aggregate_type = _ag_expr_type(target, function_types)
                if aggregate_type is None or aggregate_type.name not in structs:
                    _emit_expr(expression, output, ins.scopes, slots, fixups, function_ids, function_types)
                    output.append(_Instruction(POP, 0))
                else:
                    _emit_lvalue_address(target, output, ins.scopes, slots, fixups, function_ids, function_types)
                    _emit_aggregate_stack(expression.children[1], aggregate_type, output,
                                          ins.scopes, slots, fixups, function_ids, function_types)
                    output.append(_Instruction(DEREF_BLOCK_STORE,
                                               _struct_size(aggregate_type.name, structs)))
            else:
                _emit_expr(expression, output, ins.scopes, slots, fixups, function_ids, function_types)
                output.append(_Instruction(POP, 0))
        elif ins.op == "return":
            if ins.expr is None:
                if function.returns.name != "void":
                    raise AgError("C runtime encountered a missing return value")
                output.append(_Instruction(PUSH, 0))
            elif function.returns.name in structs:
                _emit_aggregate_stack(ins.expr, function.returns, output, ins.scopes, slots,
                                      fixups, function_ids, function_types)
            else:
                _emit_expr(ins.expr, output, ins.scopes, slots, fixups, function_ids, function_types)
                _emit_type_check(output, function.returns.name)
            output.append(_Instruction(RETURN, 0))
        elif ins.op == "branch":
            _emit_expr(ins.expr, output, ins.scopes, slots, fixups, function_ids, function_types)
            index = len(output); output.append(_Instruction(JUMP_IF_FALSE, 0))
            fixups.append((index, ins.targets[None]))
        elif ins.op == "jump":
            index = len(output); output.append(_Instruction(JUMP, 0))
            fixups.append((index, ins.targets[None]))
        elif ins.op in ("label", "empty", "complete"):
            pass
        elif ins.op == "switch":
            slot = next(switch_slots)
            _emit_expr(ins.expr, output, ins.scopes, slots, fixups, function_ids, function_types)
            output.append(_Instruction(STORE, slot)); output.append(_Instruction(POP, 0))
            dispatch = []
            for key, target in ins.targets.items():
                if key is None: continue
                if type(key) is not int or not -(1 << 31) <= key < (1 << 31):
                    raise AgError("C runtime switch cases must be signed int constants")
                output.append(_Instruction(PUSH, key))
                output.append(_Instruction(LOAD, slot))
                output.append(_Instruction(EQ, 0))
                skip = len(output); output.append(_Instruction(JUMP_IF_FALSE, 0))
                jump = len(output); output.append(_Instruction(JUMP, 0))
                dispatch.append((skip, jump, target))
                output[skip].operand = len(output)
            default_target = ins.targets.get(None, len(code))
            default_jump = len(output); output.append(_Instruction(JUMP, 0))
            fixups.append((default_jump, default_target))
            for _, jump, target in dispatch:
                fixups.append((jump, target))
        else:
            raise AgError(f"C runtime does not support statement '{ins.op}'")
        for instruction in output[instruction_start:]:
            if instruction.line == 0: instruction.line = ins.line

    before[len(code)] = len(output)
    if function.returns.name == "void":
        output.append(_Instruction(PUSH, 0))
        output.append(_Instruction(RETURN, 0))
    for index, target in fixups:
        if target not in before: raise AgError("C runtime encountered an invalid branch target")
        output[index].operand = before[target]
    return output, next_slot + switch_count


def _boundary_scalar_bits(value, ty, argument_index):
    if ty.name in _REAL_BITS:
        if type(value) not in (int, float):
            raise AgError(f"argument {argument_index} must be a finite number for {ty}")
        try:
            numeric_value = float(value)
            if not math.isfinite(numeric_value): raise OverflowError
            if ty.name == "float": struct.pack("f", numeric_value)
        except (OverflowError, ValueError):
            raise AgError(f"argument {argument_index} is out of range for {ty}") from None
        return _float_to_i64(numeric_value, ty.name)
    if ty.name == "bool":
        if type(value) is not bool: raise AgError(f"argument {argument_index} must be bool")
        return int(value)
    if ty.name in _SIGNED_BITS:
        low = -(1 << (_SIGNED_BITS[ty.name] - 1))
        high = (1 << (_SIGNED_BITS[ty.name] - 1)) - 1
        if type(value) is not int or not low <= value <= high:
            raise AgError(f"argument {argument_index} is out of range for {ty}")
        return int(value)
    if ty.name in _UNSIGNED_BITS:
        high = (1 << _UNSIGNED_BITS[ty.name]) - 1
        if type(value) is not int or not 0 <= value <= high:
            raise AgError(f"argument {argument_index} is out of range for {ty}")
        return _as_i64_bits(value)
    raise AgError(f"C runtime does not support boundary element type {ty}")


def _boundary_scalar_value(bits, ty):
    if ty.name in _REAL_BITS: return _i64_to_float(bits)
    if ty.name == "bool": return bool(bits)
    if ty.name in _UNSIGNED_BITS: return bits & ((1 << _UNSIGNED_BITS[ty.name]) - 1)
    return bits


def _encode_boundary_value(value, ty, structs, vm, path):
    if ty.name == "Array":
        if type(value) is not list or len(value) != ty.length:
            raise AgError(f"{path}: expected a list of {ty.length} elements")
        return [unit for index, item in enumerate(value)
                for unit in _encode_boundary_value(item, ty.element, structs, vm, f"{path}[{index}]")]
    if ty.name in structs:
        if type(value) is not dict or set(value) != set(structs[ty.name]):
            raise AgError(f"{path}: expected fields {', '.join(structs[ty.name])}")
        result = []
        for field_name, field_type in structs[ty.name].items():
            result.extend(_encode_boundary_value(value[field_name], field_type, structs, vm,
                                                  f"{path}.{field_name}"))
        return result
    if ty.name == "Pointer":
        if value is None: return [0]
        if not isinstance(value, AgCRef) or value._vm is not vm:
            raise AgError(f"{path}: expected a reference from this VM or None")
        if value.type != ty.element and not ty.element.accepts_target(value.type):
            raise AgError(f"{path}: expected reference to {ty.element}")
        return [value._as_pointer()]
    return [_boundary_scalar_bits(value, ty, path)]


def _decode_boundary_value(units, ty, structs, vm, path):
    if ty.name == "Array":
        width = _type_storage_units(ty.element, structs)
        return [_decode_boundary_value(units[i * width:(i + 1) * width], ty.element,
                                       structs, vm, f"{path}[{i}]")
                for i in range(ty.length)]
    if ty.name in structs:
        result, cursor = {}, 0
        for field_name, field_type in structs[ty.name].items():
            width = _type_storage_units(field_type, structs)
            result[field_name] = _decode_boundary_value(units[cursor:cursor + width],
                field_type, structs, vm, f"{path}.{field_name}")
            cursor += width
        return result
    raw = units[0]
    if ty.name == "Pointer":
        return None if raw == 0 else AgCRef(vm, raw, ty.element)
    return _boundary_scalar_value(raw, ty)


def _external_buffer_leaf_type(pointer_type, structs):
    if pointer_type.name != "Pointer":
        raise AgError(f"expected pointer parameter, got {pointer_type}")
    element_type = pointer_type.element
    while element_type.name == "Array": element_type = element_type.element
    if (element_type.name in structs or element_type.name in ("Pointer", "void") or
            element_type.name not in _SIGNED_BITS and element_type.name not in _UNSIGNED_BITS and
            element_type.name not in _REAL_BITS and element_type.name != "bool"):
        raise AgError("Python pointer buffers currently require arrays of scalar values")
    return element_type


def _host_result_bits(value, ty, function_name):
    path = f"host function {function_name} result"
    if ty.name == "void":
        if value is not None: raise AgError(f"{path}: expected void")
        return 0
    if ty.name == "bool":
        if type(value) is not bool: raise AgError(f"{path}: expected bool")
        return int(value)
    if ty.name in _REAL_BITS:
        if type(value) not in (int, float): raise AgError(f"{path}: expected {ty}")
        try:
            numeric_value = float(value)
            if not math.isfinite(numeric_value): raise OverflowError
            if ty.name == "float": struct.pack("f", numeric_value)
        except (OverflowError, ValueError):
            raise AgError(f"{path}: out of range for {ty}") from None
        return _float_to_i64(numeric_value, ty.name)
    if ty.name in _SIGNED_BITS:
        low = -(1 << (_SIGNED_BITS[ty.name] - 1))
        high = (1 << (_SIGNED_BITS[ty.name] - 1)) - 1
    elif ty.name in _UNSIGNED_BITS:
        low, high = 0, (1 << _UNSIGNED_BITS[ty.name]) - 1
    else:
        raise AgError(f"C runtime does not support host result type {ty}")
    if type(value) is not int: raise AgError(f"{path}: expected {ty}")
    if not low <= value <= high:
        raise AgError(f"{path}: integer overflow: {ty} requires {low}..{high}")
    return _as_i64_bits(value) if ty.name in _UNSIGNED_BITS else value


def _make_host_callback(function):
    for ty, _ in function.params:
        if ty.name not in _SIGNED_BITS and ty.name not in _UNSIGNED_BITS and ty.name not in _REAL_BITS and ty.name != "bool":
            raise AgError(f"C runtime host callback '{function.name}' only supports scalar parameters")
    if function.returns.name not in _SIGNED_BITS and function.returns.name not in _UNSIGNED_BITS and function.returns.name not in _REAL_BITS and function.returns.name not in ("bool", "void"):
        raise AgError(f"C runtime host callback '{function.name}' only supports scalar or void returns")

    def invoke(native_args, arg_count, native_result, error_buffer, error_capacity):
        try:
            if arg_count != len(function.params):
                raise AgError(f"{function.name} expects {len(function.params)} arguments")
            values = [_boundary_scalar_value(native_args[index], ty)
                      for index, (ty, _) in enumerate(function.params)]
            returned = function.implementation(*values)
            native_result[0] = _host_result_bits(returned, function.returns, function.name)
            return 0
        except Exception as exc:
            if isinstance(exc, AgError):
                message = str(exc)
            else:
                message = f"host function {function.name} failed ({type(exc).__name__})"
            if error_capacity:
                encoded = message.encode("utf-8", "replace")[:error_capacity - 1]
                ctypes.memset(error_buffer, 0, error_capacity)
                if encoded: ctypes.memmove(error_buffer, encoded, len(encoded))
            return 1

    return _HostCallback(invoke)


class AgCRef:
    """Typed reference to scalar or aggregate storage in a persistent C VM."""
    def __init__(self, vm, pointer, type, offset=0, bound=None):
        self._vm, self._pointer, self.type = vm, int(pointer), type
        self._offset, self._bound = offset, bound

    def _ensure_live(self):
        if self._vm.closed: raise AgError("VM is closed")
        if not self.valid: raise AgError("dangling pointer: expired AgCRef")

    def _as_pointer(self):
        self._ensure_live()
        result = ctypes.c_int64()
        self._vm._call_status(self._vm._library.ag_vm_offset(
            self._vm._handle, self._pointer, self._offset, ctypes.byref(result),
            self._vm._error, len(self._vm._error)))
        if self._bound is not None and self._bound > 0:
            bounded = ctypes.c_int64()
            self._vm._call_status(self._vm._library.ag_vm_view(
                self._vm._handle, result.value, self._bound, ctypes.byref(bounded),
                self._vm._error, len(self._vm._error)))
            return bounded.value
        return result.value

    @property
    def valid(self):
        return not self._vm.closed and bool(self._vm._library.ag_vm_valid(self._vm._handle, self._pointer))

    def offset(self, index):
        self._ensure_live()
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise AgError("reference offset must be a nonnegative integer")
        if index >= len(self): raise AgError("reference offset out of range")
        stride = _type_storage_units(self.type, self._vm.program._structs)
        advance = index * stride
        remaining_bound = None if self._bound is None else self._bound - advance
        return AgCRef(self._vm, self._pointer, self.type,
                      self._offset + advance, remaining_bound)

    def __len__(self):
        self._ensure_live()
        stride = _type_storage_units(self.type, self._vm.program._structs)
        remaining = max(0, self._vm._remaining(self._pointer) - self._offset)
        if self._bound is not None: remaining = min(remaining, self._bound)
        return remaining // stride

    def __getitem__(self, index): return self.offset(index).read()

    def __setitem__(self, index, value): self.offset(index).write(value)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def _read_units(self, count):
        result = []
        for i in range(count):
            raw = ctypes.c_int64()
            self._vm._call_status(self._vm._library.ag_vm_read(
                self._vm._handle, self._pointer, self._offset + i,
                ctypes.byref(raw), self._vm._error, len(self._vm._error)))
            result.append(raw.value)
        return result

    def read(self):
        self._ensure_live()
        units = self._read_units(_type_storage_units(self.type, self._vm.program._structs))
        return _decode_boundary_value(units, self.type, self._vm.program._structs,
                                      self._vm, "AgCRef.read")

    def write(self, value):
        self._ensure_live()
        if not writable(self.type, self._vm.program._structs):
            raise AgError("read-only AgCRef")
        units = _encode_boundary_value(value, self.type, self._vm.program._structs,
                                       self._vm, "AgCRef.write")
        available = self._vm._remaining(self._pointer) - self._offset
        if self._bound is not None: available = min(available, self._bound)
        if len(units) > available: raise AgError("pointer write out of bounds")
        for i, item in enumerate(units):
            self._vm._call_status(self._vm._library.ag_vm_write(
                self._vm._handle, self._pointer, self._offset + i, item,
                self._vm._error, len(self._vm._error)))

    def read_cstr(self):
        self._ensure_live()
        if self.type.name != "char": raise AgError("expected char pointer")
        data = bytearray()
        for index in range(len(self)):
            byte = self[index]
            if byte == 0:
                try: return data.decode("utf-8")
                except UnicodeError: raise AgError("invalid UTF-8 in character buffer") from None
            data.append(byte)
        raise AgError("unterminated character buffer")

    def write_cstr(self, text):
        self._ensure_live()
        if self.type.name != "char": raise AgError("expected char pointer")
        if not writable(self.type, self._vm.program._structs): raise AgError("read-only AgCRef")
        if type(text) is not str or "\0" in text:
            raise AgError("expected text without embedded NUL")
        try: data = text.encode("utf-8")
        except UnicodeError: raise AgError("invalid UTF-8 text") from None
        if len(data) >= len(self): raise AgError("character buffer too small")
        for index, byte in enumerate(data + b"\0"): self[index] = byte
        return len(data)

    def field(self, name):
        self._ensure_live()
        if self.type.name not in self._vm.program._structs:
            raise AgError(f"expected structure reference, got {self.type}")
        fields = _struct_field_layout(self.type.name, self._vm.program._structs)
        if name not in fields: raise AgError(f"unknown field {name} on {self.type}")
        offset, field_type, width = fields[name]
        return AgCRef(self._vm, self._pointer, self.type.member(field_type),
                      self._offset + offset, width)


def _make_cvm_host_callback(function, vm, structs):
    def invoke(native_args, arg_count, native_result, error_buffer, error_capacity):
        try:
            if arg_count != sum(_type_storage_units(ty, structs)
                                if ty.name in structs else 1 for ty, _ in function.params):
                raise AgError(f"{function.name} received an invalid argument layout")
            values, cursor = [], 0
            for ty, param_name in function.params:
                width = _type_storage_units(ty, structs) if ty.name in structs else 1
                values.append(_decode_boundary_value(
                    [native_args[cursor + i] for i in range(width)], ty, structs, vm,
                    f"{function.name} argument {param_name}"))
                cursor += width
            returned = function.implementation(*values)
            if function.returns.name == "void":
                if returned is not None: raise AgError(f"host function {function.name} result: expected void")
                native_result[0] = 0
            else:
                result_units = _encode_boundary_value(returned, function.returns, structs, vm,
                                                       f"host function {function.name} result")
                for index, unit in enumerate(result_units): native_result[index] = unit
            return 0
        except Exception as exc:
            message = str(exc) if isinstance(exc, AgError) else (
                f"host function {function.name} failed ({type(exc).__name__})")
            if error_capacity:
                encoded = message.encode("utf-8", "replace")[:error_capacity - 1]
                ctypes.memset(error_buffer, 0, error_capacity)
                if encoded: ctypes.memmove(error_buffer, encoded, len(encoded))
            return 1
    return _HostCallback(invoke)


class AgCVM:
    """Persistent C runtime SDK for checked AgLang programs."""
    def __init__(self, source, *, modules=None, memory_limit=DEFAULT_MEMORY_LIMIT):
        if type(memory_limit) is not int or memory_limit < 1:
            raise AgError("memory_limit must be a positive integer")
        self.program = source if isinstance(source, aglang.AgProgram) else aglang.compile(source, modules=modules)
        self._library = _native_library()
        functions = [fn for fn in self.program._funcs.values()
                     if fn.body is not None or fn.implementation is not None]
        self._functions_by_name = {fn.name: fn for fn in functions}
        self._function_ids = {fn.id: i for i, fn in enumerate(functions)}
        types = _FunctionTypes({fn.id: fn.returns.name for fn in functions}, self.program._structs,
            {fn.id: fn.returns for fn in functions},
            {fn.id: tuple(t for t, _ in fn.params) for fn in functions})
        self._codes, callbacks, descriptors = [], [], []
        for fn in functions:
            for ty, _ in fn.params: _check_vm_type(ty, self.program._structs)
            _check_vm_type(fn.returns, self.program._structs, allow_void=True)
            parameter_count = sum(_type_storage_units(ty, self.program._structs)
                                  if ty.name in self.program._structs else 1 for ty, _ in fn.params)
            return_count = (_type_storage_units(fn.returns, self.program._structs)
                            if fn.returns.name in self.program._structs else 1)
            if return_count > 4096:
                raise AgError(f"C runtime aggregate return exceeds 4096 values: {fn.name}")
            if fn.body is not None:
                code, nlocals = _translate(fn, self._function_ids, types, self.program._structs)
                callback = None
            else:
                callback = _make_cvm_host_callback(fn, self, self.program._structs)
                callbacks.append(callback)
                code, nlocals = [], parameter_count
            code_type = _Instruction * max(1, len(code))
            native_code = code_type(*(code or [_Instruction(RETURN, 0)]))
            self._codes.append(native_code)
            descriptors.append(_Function(ctypes.cast(native_code, ctypes.POINTER(_Instruction)),
                len(code), nlocals, parameter_count, return_count,
                ctypes.cast(callback, ctypes.c_void_p) if callback else None,
                fn.name.encode("utf-8")))
        self._callbacks = callbacks
        self._descriptor_array = (_Function * len(descriptors))(*descriptors)
        self._error = ctypes.create_string_buffer(256)
        self._executing = False
        self._python_allocations = set()
        self._handle = self._library.ag_vm_create(self._descriptor_array, len(descriptors),
            memory_limit, self._error, len(self._error))
        if not self._handle: raise AgError(self._error.value.decode("utf-8", "replace"))
        self.closed = False

    def _call_status(self, status):
        if status: raise AgError(f"runtime error: {self._error.value.decode('utf-8', 'replace')}")

    def _remaining(self, pointer):
        return int(self._library.ag_vm_remaining(self._handle, pointer))

    def alloc(self, ty="int", count=1):
        if self.closed: raise AgError("VM is closed")
        ty = ty if isinstance(ty, AgType) else AgType.parse(ty)
        if ty.name == "Pointer": _check_vm_type(ty, self.program._structs)
        else: _type_storage_units(ty, self.program._structs)
        if ty.name in ("Pointer", "void") or isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise AgError("C VM alloc requires a positive count and a value type")
        units = count * _type_storage_units(ty, self.program._structs)
        if units > (1 << 24) - 1:
            raise AgError("C VM allocation is too large")
        pointer = ctypes.c_int64()
        self._call_status(self._library.ag_vm_alloc(self._handle, units, ctypes.byref(pointer), self._error, len(self._error)))
        self._python_allocations.add(pointer.value)
        return AgCRef(self, pointer.value, ty)

    def array(self, ty, values):
        if type(values) is not list: raise AgError("array requires a list")
        if not values: raise AgError("allocation count must be positive")
        ref = self.alloc(ty, len(values))
        try:
            for index, value in enumerate(values): ref[index] = value
        except Exception:
            self.free(ref)
            raise
        return ref

    def function(self, name, *, params=None, returns=None):
        if self.closed: raise AgError("VM is closed")
        fn = self._functions_by_name.get(name)
        if fn is None or fn.body is None: raise AgError(f"no AgLang source function {name}")
        actual_params = tuple(ty for ty, _ in fn.params)
        if ((params is not None and params != actual_params) or
                (returns is not None and returns != fn.returns)):
            raise AgError(f"signature mismatch for {name}: expected source signature "
                          f"{fn.returns} {name}({', '.join(map(str, actual_params))})")
        def invoke(*args):
            if self.closed: raise AgError("VM is closed")
            if self._executing: raise AgError("VM is already executing")
            if len(args) != len(fn.params): raise AgError(f"{name} expects {len(fn.params)} arguments")
            encoded = []
            for value, (ty, param_name) in zip(args, fn.params):
                encoded.extend(_encode_boundary_value(value, ty, self.program._structs,
                                                       self, f"{name} argument {param_name}"))
            native_args = (ctypes.c_int64 * max(1, len(encoded)))(*(encoded or [0]))
            fn_return_count = (_type_storage_units(fn.returns, self.program._structs)
                               if fn.returns.name in self.program._structs else 1)
            native_result = (ctypes.c_int64 * fn_return_count)()
            self._executing = True
            try:
                self._call_status(self._library.ag_vm_execute(self._handle, self._function_ids[fn.id],
                    native_args if encoded else None, len(encoded), native_result, fn_return_count,
                    self._error, len(self._error)))
                if fn.returns.name == "void": return None
                return _decode_boundary_value(list(native_result), fn.returns,
                    self.program._structs, self, f"{name} result")
            finally:
                self._executing = False
        invoke.__name__ = name
        return invoke

    def free(self, ref):
        if self.closed: raise AgError("VM is closed")
        if (not isinstance(ref, AgCRef) or ref._vm is not self or ref._offset != 0
                or ref._pointer not in self._python_allocations):
            raise AgError("vm.free requires a Python-owned base reference")
        self._call_status(self._library.ag_vm_free(self._handle, ref._pointer, self._error, len(self._error)))
        self._python_allocations.discard(ref._pointer)

    def close(self):
        if self._executing: raise AgError("cannot close an executing VM")
        if not self.closed:
            self._library.ag_vm_destroy(self._handle)
            self._handle = None
            self._python_allocations.clear()
            self.closed = True

    def __enter__(self):
        if self.closed: raise AgError("VM is closed")
        return self

    def __exit__(self, *exc): self.close()


def run(source: str, function: str = "main", args=(), *, modules=None):
    """Compile with AgLang's front end, then execute the supported subset in C."""
    program = aglang.compile(source, modules=modules)
    compiled = program._funcs.get(function)
    if compiled is None or compiled.body is None:
        raise AgError(f"no AgLang source function {function}")
    if not isinstance(args, (tuple, list)):
        raise AgError("args must be a tuple or list")
    for ty, _ in compiled.params:
        if ty.name in program._structs:
            raise AgError("C runtime does not support structure values at the Python boundary")
        if ty.name == "Pointer":
            _external_buffer_leaf_type(ty, program._structs)
        else:
            _check_supported_type(ty)
    if compiled.returns.name in program._structs:
        raise AgError("C runtime does not support structure values at the Python boundary")
    if compiled.returns.name == "Pointer":
        raise AgError("C runtime does not support pointer returns at the Python boundary")
    _check_supported_type(compiled.returns, allow_void=True)
    if len(args) != len(compiled.params):
        raise AgError(f"{function} expects {len(compiled.params)} arguments")

    encoded_args, external_buffers, buffer_storage, writebacks = [], [], [], []
    flat_argument_index = 0
    for index, (value, (ty, _)) in enumerate(zip(args, compiled.params)):
        if ty.name == "Pointer":
            if value is None:
                encoded_args.append(0)
            else:
                if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
                    raise AgError(f"pointer argument {index} must be None or a list/tuple of scalar values")
                if not value:
                    raise AgError(f"pointer argument {index} buffer must contain at least one element")
                if len(value) >= (1 << 24):
                    raise AgError(f"pointer argument {index} buffer is too large")
                leaf_type = _external_buffer_leaf_type(ty, program._structs)
                encoded = [_boundary_scalar_bits(item, leaf_type, index) for item in value]
                native_buffer_type = ctypes.c_int64 * len(encoded)
                native_buffer = native_buffer_type(*encoded)
                buffer_storage.append(native_buffer)
                external_buffers.append(_ExternalBuffer(flat_argument_index, native_buffer, len(encoded)))
                if isinstance(value, list): writebacks.append((value, native_buffer, leaf_type))
                encoded_args.append(0)
            flat_argument_index += 1
        else:
            encoded_args.append(_boundary_scalar_bits(value, ty, index))
            flat_argument_index += 1

    functions = [fn for fn in program._funcs.values()
                 if fn.body is not None or fn.implementation is not None]
    function_ids = {fn.id: index for index, fn in enumerate(functions)}
    function_types = _FunctionTypes({fn.id: fn.returns.name for fn in functions}, program._structs,
                                    {fn.id: fn.returns for fn in functions},
                                    {fn.id: tuple(ty for ty, _ in fn.params) for fn in functions})
    if compiled.id not in function_ids: raise AgError(f"no AgLang source function {function}")
    instruction_arrays, descriptors, callback_refs = [], [], []
    for fn in functions:
        for ty, _ in fn.params:
            if ty.name == "Array": raise AgError("C runtime does not support array parameters")
            _check_vm_type(ty, program._structs)
        _check_vm_type(fn.returns, program._structs, allow_void=True)
        parameter_count = sum(_type_storage_units(ty, program._structs)
                              if ty.name in program._structs else 1 for ty, _ in fn.params)
        return_count = (_type_storage_units(fn.returns, program._structs)
                        if fn.returns.name in program._structs else 1)
        if return_count > 4096:
            raise AgError("C runtime aggregate return exceeds 4096 values")
        if fn.body is not None:
            instructions, local_count = _translate(fn, function_ids, function_types, program._structs)
            callback_pointer = None
        else:
            if any(ty.name in program._structs or ty.name == "Pointer" for ty, _ in fn.params):
                raise AgError(f"C runtime host callback '{fn.name}' has unsupported aggregate or pointer parameters")
            if fn.returns.name in program._structs or fn.returns.name == "Pointer":
                raise AgError(f"C runtime host callback '{fn.name}' has an unsupported aggregate or pointer return")
            callback = _make_host_callback(fn)
            callback_refs.append(callback)
            instructions, local_count = [], parameter_count
            callback_pointer = ctypes.cast(callback, ctypes.c_void_p)
        array_type = _Instruction * max(1, len(instructions))
        code = array_type(*(instructions or [_Instruction(RETURN, 0)]))
        instruction_arrays.append(code)
        descriptors.append(_Function(ctypes.cast(code, ctypes.POINTER(_Instruction)),
                                     len(instructions), local_count, parameter_count,
                                     return_count, callback_pointer, fn.name.encode("utf-8")))

    function_array_type = _Function * len(descriptors)
    native_functions = function_array_type(*descriptors)
    native_args_type = ctypes.c_int64 * max(1, len(encoded_args))
    native_args = native_args_type(*(encoded_args or [0]))
    external_buffer_type = _ExternalBuffer * max(1, len(external_buffers))
    native_buffers = external_buffer_type(*(external_buffers or [_ExternalBuffer()]))
    result, error = ctypes.c_int64(), ctypes.create_string_buffer(256)
    status = _native_library().ag_execute(
        native_functions, len(descriptors), function_ids[compiled.id],
        native_args if encoded_args else None, len(encoded_args),
        native_buffers if external_buffers else None, len(external_buffers),
        ctypes.byref(result), error, len(error))
    for original, native_buffer, element_type in writebacks:
        original[:] = [_boundary_scalar_value(item, element_type) for item in native_buffer]
    if status: raise AgError(f"runtime error: {error.value.decode('utf-8', 'replace')}")
    if compiled.returns.name == "void": return None
    if compiled.returns.name in _REAL_BITS: return _i64_to_float(result.value)
    if compiled.returns.name == "bool": return bool(result.value)
    if compiled.returns.name in _UNSIGNED_BITS:
        return result.value & ((1 << _UNSIGNED_BITS[compiled.returns.name]) - 1)
    return result.value
