"""Shared numeric rules for constant folding and runtime evaluation."""
from __future__ import annotations

import math
import struct

from .errors import AgError


INTEGRAL = {"bool", "char", "int"}
REAL = {"float", "double"}
NUMERIC = INTEGRAL | REAL
INTEGER_OPS = {"+", "-", "*", "/", "%", "<<", ">>", "&", "^", "|"}
ASSIGNMENTS = {"="} | {op + "=" for op in INTEGER_OPS}


def real_value(value, kind):
    try:
        result = float(value)
        if kind == "float": result = struct.unpack("f", struct.pack("f", result))[0]
    except OverflowError:
        raise AgError("floating-point overflow") from None
    if not math.isfinite(result): raise AgError("non-finite floating-point value")
    return result


def convert_value(value, kind):
    if kind == "void": return None
    if kind == "bool": return bool(value)
    if kind in REAL: return real_value(value, kind)
    if kind == "int": return checked(int(value))
    if kind == "char": return int(value) & 255
    return value



def integer_unary(op, value):
    if op == "+": return value
    if op == "~": return ~value
    return checked(-value)



def arithmetic(op, a, b):
    if type(a) is float or type(b) is float:
        if op == "+": return a + b
        if op == "-": return a - b
        if op == "*": return a * b
        if b == 0: raise AgError("division by zero")
        return a / b
    if op == "&": return a & b
    if op == "^": return a ^ b
    if op == "|": return a | b
    if op in ("<<", ">>"):
        if not 0 <= b < 64: raise AgError("shift count must be in 0..63")
        return checked(a << b) if op == "<<" else a >> b
    if op=="+": return checked(a+b)
    if op=="-": return checked(a-b)
    if op=="*": return checked(a*b)
    if op in ("/","%"):
        if b==0: raise AgError("division by zero")
        if a == -9223372036854775808 and b == -1: raise AgError("integer overflow")
        q=abs(a)//abs(b) * (-1 if (a<0) != (b<0) else 1)
        return q if op=="/" else a-q*b


def checked(v):
    if v < -9223372036854775808 or v > 9223372036854775807: raise AgError("integer overflow")
    return v
