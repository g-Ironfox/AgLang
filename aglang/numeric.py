"""Shared numeric rules for constant folding and runtime evaluation."""
from __future__ import annotations

import math
import operator
import struct

from .errors import AgError


# Fixed LP64 model, independent of the Python host ABI. Rank distinguishes
# long from long long even though both occupy eight bytes.
SIGNED = ("signed char", "short", "int", "long", "long long")
UNSIGNED = ("unsigned char", "unsigned short", "unsigned int", "unsigned long", "unsigned long long")
RANK = {name: rank for family in (SIGNED, UNSIGNED) for rank, name in enumerate(family)}
RANK.update(char=0, bool=0)
WIDTH = {name: (8, 16, 32, 64, 64)[rank] for name, rank in RANK.items()}
LIMITS = {name: (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if name in SIGNED
          else (0, (1 << bits) - 1) for name, bits in WIDTH.items()}
LIMITS["bool"] = (0, 1)
INTEGRAL = set(WIDTH)
SPECIFIERS = {"signed", "unsigned", "char", "short", "int", "long"}
ALIASES = {"size_t": "unsigned long", "ptrdiff_t": "long", "_Bool": "bool",
           "intptr_t": "long", "uintptr_t": "unsigned long",
           "intmax_t": "long", "uintmax_t": "unsigned long"}
for rank, bits in enumerate((8, 16, 32, 64)):
    ALIASES[f"int{bits}_t"] = SIGNED[rank]
    ALIASES[f"uint{bits}_t"] = UNSIGNED[rank]

REAL = {"float", "double"}
NUMERIC = INTEGRAL | REAL
INTEGER_OPS = {"+", "-", "*", "/", "%", "<<", ">>", "&", "^", "|"}
COMPARISONS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, ">": operator.gt,
               "<=": operator.le, ">=": operator.ge}
ASSIGNMENTS = {"="} | {op + "=" for op in INTEGER_OPS}


def integer_type(words):
    parts = list(words)
    sign = "unsigned" if "unsigned" in parts else "signed" if "signed" in parts else None
    if sign: parts.remove(sign)
    if parts == ["char"]:
        return sign + " char" if sign else "char"
    if "int" in parts: parts.remove("int")
    if parts not in ([], ["short"], ["long"], ["long", "long"]):
        raise AgError("invalid integer type: " + " ".join(words))
    return ("unsigned " if sign == "unsigned" else "") + (" ".join(parts) or "int")


def integer_literal(text):
    digits = text.rstrip("uUlL")
    suffix = text[len(digits):]
    if suffix.lower() not in ("", "u", "l", "ll", "ul", "ull", "lu", "llu") or ("L" in suffix and "l" in suffix):
        raise AgError("invalid integer suffix")
    hex_value = digits.lower().startswith("0x")
    base = 16 if hex_value else 8 if digits.startswith("0") else 10
    digits = (digits[2:] if hex_value else digits).lstrip("0") or "0"
    if len(digits) > 22: raise AgError("integer literal out of range")
    try: value = int(digits, base)
    except ValueError: raise AgError("invalid octal literal") from None
    for rank in range(2 + suffix.lower().count("l"), 5):
        if "u" not in suffix.lower() and value <= LIMITS[SIGNED[rank]][1]: return value, SIGNED[rank]
        if (base != 10 or "u" in suffix.lower()) and value <= LIMITS[UNSIGNED[rank]][1]:
            return value, UNSIGNED[rank]
    raise AgError("integer literal out of range")


def promote(kind):
    return "int" if kind in INTEGRAL and RANK[kind] < RANK["int"] else kind


def common_type(a, b):
    if "double" in (a, b): return "double"
    if "float" in (a, b): return "float"
    a, b = promote(a), promote(b)
    if RANK[a] < RANK[b]: a, b = b, a
    if a in UNSIGNED or b in SIGNED or WIDTH[a] > WIDTH[b]: return a
    return UNSIGNED[RANK[a]]


def checked(value, kind="int"):
    low, high = LIMITS[kind]
    if not low <= value <= high: raise AgError(f"integer overflow: {kind} requires {low}..{high}")
    return value


def real_value(value, kind):
    try:
        result = float.fromhex(value) if isinstance(value, str) and value.lower().startswith("0x") else float(value)
        if kind == "float": result = struct.unpack("f", struct.pack("f", result))[0]
    except OverflowError:
        raise AgError("floating-point overflow") from None
    if not math.isfinite(result): raise AgError("non-finite floating-point value")
    return result


def convert_value(value, kind):
    if kind == "void": return None
    if kind == "bool": return bool(value)
    if kind in REAL: return real_value(value, kind)
    if kind in SIGNED: return checked(int(value), kind)
    if kind in INTEGRAL:
        converted = int(value)
        return converted & LIMITS[kind][1]
    return value


def integer_unary(op, value, kind):
    if op == "+": return value
    return convert_value(~value if op == "~" else -value, kind)


def arithmetic(op, a, b, kind):
    if op == "+": result = a + b
    elif op == "-": result = a - b
    elif op == "*": result = a * b
    elif op == "&": result = a & b
    elif op == "^": result = a ^ b
    elif op == "|": result = a | b
    elif op in ("<<", ">>"):
        width = WIDTH[kind]
        if not 0 <= b < width: raise AgError(f"shift count must be in 0..{width-1}")
        if op == "<<" and a < 0: raise AgError("left shift of negative value")
        result = a << b if op == "<<" else a >> b
    elif op in ("/", "%"):
        if b == 0: raise AgError("division by zero")
        if kind in REAL: return real_value(a / b, kind)
        if kind in SIGNED and a == LIMITS[kind][0] and b == -1: raise AgError("integer overflow")
        q = abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
        result = q if op == "/" else a - q * b
    else: raise AgError(f"unsupported arithmetic operator {op}")
    return convert_value(result, kind)
