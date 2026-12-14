"""Small reference interpreter for AgLang v0.1."""
from __future__ import annotations

import argparse
import builtins
import math
import struct
from copy import deepcopy
import json
import re
import sys
from dataclasses import dataclass, replace
from typing import Callable, Mapping


@dataclass(frozen=True)
class HostFunction:
    """A typed function implemented by the embedding host."""
    params: tuple[AgType, ...]
    returns: AgType
    implementation: Callable[..., object]


@dataclass(frozen=True)
class HostModule:
    """Types and functions explicitly made available to AgLang programs."""
    structs: Mapping[str, Mapping[str, AgType]]
    functions: Mapping[str, HostFunction]


class AgError(Exception):
    pass


@dataclass
class Token:
    kind: str
    value: str | bytes
    line: int
    col: int


INTEGRAL = {"bool", "char", "int"}
REAL = {"float", "double"}
NUMERIC = INTEGRAL | REAL
KEYWORDS = {"typedef", "enum", "switch", "case", "default", "do"}
NUMBER = re.compile(r"0[xX][0-9a-fA-F]+|(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fF]?|[0-9]+[eE][+-]?[0-9]+[fF]?|[0-9]+")


def real_value(value, kind):
    try:
        result = float(value)
        if kind == "float": result = struct.unpack("f", struct.pack("f", result))[0]
    except OverflowError:
        raise AgError("floating-point overflow") from None
    if not math.isfinite(result): raise AgError("non-finite floating-point value")
    return result


INTEGER_OPS = {"+", "-", "*", "/", "%", "<<", ">>", "&", "^", "|"}
ASSIGNMENTS = {"="} | {op + "=" for op in INTEGER_OPS}


INCLUDE = re.compile(r'#[ \t]*include[ \t]*(?:<([A-Za-z_][A-Za-z_0-9]*)\.h>|"([A-Za-z_][A-Za-z_0-9]*)\.h")')


def lex(source: str) -> list[Token]:
    if source.startswith("\ufeff"):
        source = source[1:]
    tokens: list[Token] = []
    i = 0
    line = col = 1
    two = {"==", "!=", "<=", ">=", "&&", "||", "++", "--",
           "<<", ">>", "->"} | {op for op in ASSIGNMENTS if len(op) == 2}
    while i < len(source):
        c = source[i]
        if c.isspace():
            if c == "\n": line, col = line + 1, 1
            else: col += 1
            i += 1
            continue
        if source.startswith("//", i):
            # 跳过单行注释
            while i < len(source) and source[i] != "\n": i += 1; col += 1
            continue
        if source.startswith("/*", i):
            # 多行注释
            start = line, col
            i += 2; col += 2
            while i < len(source) and not source.startswith("*/", i):
                # 跨行
                if source[i] == "\n": line, col = line + 1, 1
                else: col += 1
                i += 1
            if i == len(source): raise AgError(f"{start[0]}:{start[1]}: unterminated block comment")  # 未闭合的跨行注释
            i += 2; col += 2
            continue
        ln, cl = line, col
        if c == "#":
            header = INCLUDE.match(source, i)
            if not header or (tokens and tokens[-1].line == line):
                raise AgError(f'{ln}:{cl}: expected #include <name.h> or #include "name.h" on its own line')
            tokens.append(Token("#include" if header[1] else "#library", header[1] or header[2], ln, cl))
            col += header.end() - i
            i = header.end()
            continue
        if c in ('"', "'"):
            quote = c
            i += 1; col += 1
            data = bytearray()
            while i < len(source) and source[i] != quote:
                ch = source[i]
                if ch in "\r\n": raise AgError(f"{ln}:{cl}: line break in literal")
                if ch == "\\":
                    i += 1; col += 1
                    if i == len(source): break
                    esc = source[i]
                    escapes = {"\\": 92, '"': 34, "'": 39, "n": 10, "r": 13, "t": 9,
                               "a": 7, "b": 8, "f": 12, "v": 11, "?": 63}
                    if esc in escapes:
                        data.append(escapes[esc])
                    elif esc == "x" or esc in "01234567":
                        digits = "0123456789abcdefABCDEF" if esc == "x" else "01234567"
                        start = i + (esc == "x")
                        end = start
                        value = 0
                        while end < len(source) and source[end] in digits and (esc == "x" or end-start < 3):
                            value = value * (16 if esc == "x" else 8) + int(source[end], 16)
                            if value > 255: raise AgError(f"{ln}:{cl}: escape exceeds one byte")
                            end += 1
                        if end == start: raise AgError(f"{ln}:{cl}: missing hexadecimal digits")
                        data.append(value)
                        col += end-i-1; i = end-1
                    else: raise AgError(f"{line}:{col}: invalid escape \\{esc}")
                else:
                    data.extend(ch.encode("utf-8"))
                i += 1; col += 1
            if i == len(source): raise AgError(f"{ln}:{cl}: unterminated literal")
            i += 1; col += 1
            if quote == "'" and len(data) != 1: raise AgError(f"{ln}:{cl}: expected one byte")
            tokens.append(Token("character" if quote == "'" else "string", bytes(data), ln, cl))
            continue
        if c.isascii() and (c.isalpha() or c == "_"):
            # 处理标识符和关键字
            j = i
            while i < len(source) and source[i].isascii() and (source[i].isalnum() or source[i] == "_"): i += 1; col += 1
            word = source[j:i]
            tokens.append(Token(word if word in KEYWORDS or word in {
                "struct", "const", "if", "else",
                "while", "for", "break", "continue", "return", "true", "false", "NULL", "alloc", "free", "sizeof",
            } else "id", word, ln, cl)); continue
        if number := NUMBER.match(source, i):
            text = number[0]
            kind = "int" if text.isdigit() or text.lower().startswith("0x") else "real"
            tokens.append(Token(kind, text, ln, cl))
            i = number.end(); col += len(text); continue
        if source[i:i+3] in ("<<=", ">>="):
            op = source[i:i+3]
            tokens.append(Token(op, op, ln, cl)); i += 3; col += 3; continue
        op = source[i:i+2]
        # 处理长度为二的运算符
        if op in two: tokens.append(Token(op, op, ln, cl)); i += 2; col += 2; continue
        # 处理长度为一的符号
        if c in "{}()[];,:?.+-*/%!<>&|^~ =":
            if c != " ": tokens.append(Token(c, c, ln, cl))
            i += 1; col += 1; continue
        raise AgError(f"{ln}:{cl}: invalid character {c!r}")
    tokens.append(Token("eof", "", line, col))
    return tokens


@dataclass
class Expr:
    op: str
    value: object = None
    children: list[Expr] | None = None
    line: int = 1
    function_id: int | None = None
    numeric_target: str | None = None
    precision: str | None = None


@dataclass
class Stmt:
    op: str
    value: object = None
    children: list[object] | None = None
    line: int = 1


@dataclass(frozen=True)
class AgType:
    name: str
    element: AgType | None = None
    length: builtins.int | Expr | None = None
    const: builtins.bool = False

    @classmethod
    def int(cls, *, const=False) -> AgType:
        return cls("int", const=const)

    @classmethod
    def float(cls, *, const=False) -> AgType:
        return cls("float", const=const)

    @classmethod
    def double(cls, *, const=False) -> AgType:
        return cls("double", const=const)

    @classmethod
    def char(cls, *, const=False) -> AgType:
        return cls("char", const=const)

    @classmethod
    def bool(cls, *, const=False) -> AgType:
        return cls("bool", const=const)

    @classmethod
    def void(cls) -> AgType:
        return cls("void")

    @classmethod
    def struct(cls, name: str, *, const=False) -> AgType:
        if not isinstance(name, str): raise AgError("expected a structure name")
        Parser.export_name(name)
        return cls(name, const=const)

    @classmethod
    def pointer(cls, element: AgType, *, const=False) -> AgType:
        if not isinstance(element, AgType) or element.name == "void":
            raise AgError("expected an AgType value type as pointer target")
        return cls("Pointer", element, const=const)

    @classmethod
    def array(cls, element: AgType, length: builtins.int) -> AgType:
        if not isinstance(element, AgType) or element.name == "void":
            raise AgError("expected an AgType value type as array element")
        if type(length) is not int or not 1 <= length <= 1_000_000:
            raise AgError("expected a positive fixed array length")
        return cls("Array", element, length)

    @classmethod
    def parse(cls, source: str) -> AgType:
        """Parse one abstract AgLang type. Structure names bind with the program."""
        if not isinstance(source, str) or len(source) > 1_000_000:
            raise AgError("expected a type string of at most 1,000,000 characters")
        try:
            parser = Parser(source)
            # Standalone signatures can refer to a structure before registration.
            base = next(token for token in parser.ts if token.kind != "const")
            if base.kind == "id" and base.value not in parser.known_types:
                Parser.export_name(base.value)
                parser.known_types.add(base.value)
            ty, _ = parser.declarator(abstract=True)
            if parser.t.kind != "eof": raise AgError("unexpected token after type name")
            checker = Checker({}, {})
            checker.visible_funcs, checker.visible_structs = set(), set()
            def resolve(t):
                if t.name == "Pointer": return cls.pointer(resolve(t.element), const=t.const)
                if t.name == "Array":
                    if t.length is None: raise AgError("expected a fixed array length")
                    return cls.array(resolve(t.element), checker.constant(t.length, []))
                return t
            return resolve(ty)
        except RecursionError:
            raise AgError("type nesting is too deep") from None

    def qualified(self, const=True):
        # An array's qualification belongs to its elements, through all rows.
        if self.name == "Array": return replace(self, element=self.element.qualified(const))
        return self if self.const == const else replace(self, const=const)

    def accepts_target(self, actual):
        # Only the immediate pointed-to object may gain const. In particular,
        # int ** cannot become const int ** through this conversion.
        return self == actual or self == actual.qualified()

    def member(self, field):
        return field.qualified() if self.const else field

    def __str__(self):
        base, declarator = self, ""
        while base.name in ("Pointer", "Array") and base.element is not None:
            if base.name == "Array":
                declarator += f"[{base.length or ''}]"
            else:
                declarator = ("* const" if base.const else "*") + declarator
                if base.element.name == "Array": declarator = f"({declarator})"
            base = base.element
        gap = " " if declarator.startswith("(") else ""
        return ("const " if base.const else "") + base.name + gap + declarator


@dataclass(frozen=True)
class Function:
    id: int
    name: str
    returns: AgType
    params: tuple[tuple[AgType, str], ...]
    body: Stmt | None = None
    implementation: Callable[..., object] | None = None
    builtin: bool = False
    library: str | None = None


def writable(ty, structs):
    # Replacing a whole aggregate must not overwrite an embedded const field.
    seen = set()
    def visit(t):
        if t.const: return False
        if t.name == "Array": return visit(t.element)
        if t.name not in structs or t.name in seen: return True
        seen.add(t.name)
        return all(visit(field) for field in structs[t.name].values())
    return visit(ty)


class Parser:
    def __init__(self, source: str, modules=None, libraries=None):
        self.ts = lex(source); self.i = 0; self.known_types = {"int", "bool", "char", "float", "double", "void"}
        self.modules = modules or {}; self.included_modules = set()
        self.libraries = libraries or {}
        self.included_libraries = set()
        self.library_stack = []
        self.source_size = len(source)
        self.aliases = {}
        self.enums = {}
        self.prototypes = {}
        self.tags = set()
        self.enum_tags = set()
        self.anon = 0
    @property
    def t(self): return self.ts[self.i]
    def take(self, kind=None):
        t = self.t
        if kind and t.kind != kind: raise AgError(f"{t.line}:{t.col}: expected {kind}, got {t.value or 'end of file'}")
        if t.kind == "eof": raise AgError(f"{t.line}:{t.col}: unexpected end of file")
        self.i += 1; return t
    def accept(self, kind):
        if self.t.kind == kind: return self.take()
        return None
    def name(self):
        t = self.take("id")
        if t.value in {"int", "bool", "char", "float", "double", "void", "Array", "Pointer", "Null", "strlen", "strcmp"}:
            raise AgError(f"{t.line}:{t.col}: reserved name {t.value}")
        return t.value
    def is_type_start(self):
        return self.t.kind in ("const", "struct", "enum") or (self.t.kind == "id" and self.t.value in self.known_types)
    def qualifier(self):
        found = False
        while self.accept("const"): found = True
        return found
    def declarator(self, base=None, *, abstract=False, parameter=False):
        # Collect operators from the identifier out, then apply inside out.
        def operators():
            stars = []
            while self.accept("*"): stars.append(("Pointer", None, self.qualifier()))
            if self.accept("("):
                if abstract and self.t.kind == ")": raise AgError("empty abstract declarator")
                name, ops = operators()
                self.take(")")
            else:
                name, ops = None if abstract or (parameter and self.t.kind != "id") else self.name(), []
            while self.accept("["):
                fixed = parameter and not ops and self.qualifier()
                length = None if self.t.kind == "]" else self.expr()
                self.take("]")
                ops.append(("Array", length, fixed))
            ops.extend(reversed(stars))
            return name, ops

        ty = base or self.base_type()
        name, ops = operators()
        for kind, length, const in reversed(ops): ty = AgType(kind, ty, length, const)
        return ty, name

    def base_type(self):
        const = self.qualifier()
        tag = self.take().kind if self.t.kind in ("struct", "enum") else None
        token = self.take("id"); n = token.value
        if tag == "struct" and n not in self.tags: raise AgError(f"unknown struct {n}")
        if tag == "enum" and n not in self.enum_tags: raise AgError(f"unknown enum {n}")
        if n not in self.known_types: raise AgError(f"{token.line}:{token.col}: type {n} must be declared before use")
        ty = deepcopy(self.aliases[n]) if n in self.aliases else AgType(n)
        return ty.qualified() if self.qualifier() or const else ty

    def typ(self):
        ty = self.base_type()
        while self.accept("*"): ty = AgType("Pointer", ty, const=self.qualifier())
        return ty
    def program(self):
        structs = {}
        text = AgType("Pointer", AgType("char", const=True))
        funcs = {
            "strlen": Function(0, "strlen", AgType("int"), ((text, "s"),), builtin=True),
            "strcmp": Function(1, "strcmp", AgType("int"), ((text, "a"), (text, "b")), builtin=True),
        }
        self.structs = structs
        self.declarations(structs, funcs)
        for name in self.prototypes:
            if name not in funcs: raise AgError(f"function {name} declared but not defined")
        if "main" in funcs and (funcs["main"].returns != AgType("int") or funcs["main"].params):
            raise AgError("program must define int main()")
        return structs, funcs

    def include_library(self, name, structs, funcs):
        if name in self.included_libraries: return
        if name in self.library_stack:
            raise AgError("circular library include: " + " -> ".join(self.library_stack + [name]))
        if name not in self.libraries: raise AgError(f'unknown AgLang library "{name}.h"')
        source = self.libraries[name]
        if not isinstance(source, str): raise AgError(f"{name}.h: expected AgLang source text")
        self.source_size += len(source)
        if self.source_size > 1_000_000: raise AgError("combined source exceeds 1,000,000 characters")
        # Separate token streams prevent declarations from spanning files.
        # Symbols and function IDs belong to the same compilation unit.
        saved = self.ts, self.i
        self.library_stack.append(name)
        try:
            self.ts, self.i = lex(source), 0
            self.declarations(structs, funcs)
            self.included_libraries.add(name)
        except AgError as exc:
            raise AgError(f"{name}.h: {exc}") from None
        finally:
            self.library_stack.pop()
            self.ts, self.i = saved

    def declarations(self, structs, funcs):
        while self.t.kind != "eof":
            if header := self.accept("#include") or self.accept("#library"):
                if self.t.kind != "eof" and self.t.line == header.line:
                    raise AgError(f"{header.line}: unexpected token after #include")
                module = header.value
                if header.kind == "#library":
                    self.include_library(module, structs, funcs)
                    continue
                if module in self.included_modules: continue
                if module not in self.modules:
                    raise AgError(f"{header.line}: unknown host module {module} for <{module}.h>")
                self.included_modules.add(module)
                for name, fields in self.modules[module].structs.items():
                    self.export_name(name)
                    if name in structs or name in funcs: raise AgError(f"duplicate declaration {name}")
                    for field, ty in fields.items():
                        self.export_name(field)
                        element = ty
                        while isinstance(element, AgType) and element.name in ("Array", "Pointer"):
                            element = element.element
                        if not isinstance(element, AgType) or element.name not in self.known_types - {"void"}:
                            raise AgError(f"host structure {name} field {field} uses an undeclared type")
                    structs[name] = dict(fields); self.known_types.add(name); self.tags.add(name)
                for name, function in self.modules[module].functions.items():
                    self.export_name(name)
                    if name in funcs or name in structs: raise AgError(f"duplicate declaration {name}")
                    params = tuple((ty, f"arg{i}") for i, ty in enumerate(function.params))
                    funcs[name] = Function(len(funcs), name, function.returns, params,
                                           implementation=function.implementation)
                continue
            if self.accept("typedef"):
                self.typedef(); continue
            if self.tag_definition():
                self.define_tag(); self.accept(";"); continue
            rt = self.typ(); n = self.name()
            if self.library_stack and n == "main": raise AgError("library cannot define main")
            self.take("("); params = []
            if self.t.value == "void" and self.ts[self.i+1].kind == ")": self.take()
            elif self.t.kind != ")":
                while True:
                    params.append(self.declarator(parameter=True))
                    if not self.accept(","): break
            self.take(")")
            if n in funcs or n in self.known_types or n in self.enums: raise AgError(f"duplicate declaration {n}")
            if self.t.kind == ";" or n in self.prototypes:
                checker = Checker(structs, funcs)
                signature = (rt, tuple(checker.parameter_type(t, []).qualified(False) for t, _ in params))
                if self.prototypes.setdefault(n, signature) != signature:
                    raise AgError(f"conflicting declaration for {n}")
                if self.accept(";"): continue
            if any(name is None for _, name in params): raise AgError("definition requires named parameters")
            body = self.block()
            body.value = (set(funcs) | set(self.prototypes) | {n}, set(structs))
            library = self.library_stack[-1] if self.library_stack else None
            funcs[n] = Function(len(funcs), n, rt, tuple(params), body=body, library=library)

    def tag_definition(self):
        return self.t.kind in ("struct", "enum") and (self.ts[self.i+1].kind == "{" or
            (self.ts[self.i+1].kind == "id" and self.ts[self.i+2].kind in ("{", ";")))

    def define_tag(self):
        kind = self.take().kind
        if self.t.kind == "{":
            self.anon += 1
            name = f"@anonymous{self.anon}"
        else: name = self.name()
        if name in self.structs or name in self.enum_tags or (name in self.known_types and name not in self.tags):
            raise AgError(f"duplicate declaration {name}")
        self.known_types.add(name)
        if kind == "enum":
            self.enum_tags.add(name); self.aliases[name] = AgType.int()
            self.take("{"); value = -1
            while True:
                key = self.name()
                if key in self.enums or key in self.known_types: raise AgError(f"duplicate enumerator {key}")
                if self.accept("="): value = Checker(self.structs, {}).constant(self.expr(self.ASSIGN), [])
                else: value = Interpreter.checked(value + 1)
                self.enums[key] = value
                if not self.accept(",") or self.t.kind == "}": break
            self.take("}")
            return AgType.int()
        self.tags.add(name)
        if self.t.kind == ";": return AgType(name)
        self.take("{"); fields = {}
        while self.t.kind != "}":
            base = self.base_type()
            while True:
                ty, field = self.declarator(base)
                element = ty
                while element.name == "Array": element = element.element
                if element.name in self.tags and element.name not in self.structs:
                    raise AgError(f"recursive value field {name}.{field} requires a pointer")
                if field in fields: raise AgError(f"duplicate field {field}")
                fields[field] = ty
                if not self.accept(","): break
            self.take(";")
        self.take("}"); self.structs[name] = fields
        return AgType(name)

    def typedef(self):
        if self.tag_definition(): base = self.define_tag()
        else:
            if self.t.kind == "struct" and self.ts[self.i+1].kind == "id":
                name = self.ts[self.i+1].value
                self.tags.add(name); self.known_types.add(name)
            base = self.base_type()
        while True:
            ty, name = self.declarator(base)
            if name in self.known_types and self.aliases.get(name, AgType(name)) != ty:
                raise AgError(f"conflicting typedef {name}")
            self.aliases[name] = ty; self.known_types.add(name)
            if not self.accept(","): break
        self.take(";")

    @staticmethod
    def export_name(name):
        if not name.isascii() or not name.isidentifier() or name in KEYWORDS or name in {
            "struct", "const", "if", "else", "while", "for",
            "break", "continue", "return", "true", "false", "int", "bool", "char", "float", "double", "void",
            "Array", "Pointer", "Null", "NULL", "alloc", "free", "sizeof", "strlen", "strcmp", "main"
        }: raise AgError(f"invalid host export name {name}")
    def block(self):
        start = self.take("{"); out = []
        outer = self.known_types, self.aliases, self.enums, self.tags, self.enum_tags
        self.known_types, self.aliases, self.enums, self.tags, self.enum_tags = (x.copy() for x in outer)
        while self.t.kind != "}": out.append(self.statement())
        self.known_types, self.aliases, self.enums, self.tags, self.enum_tags = outer
        self.take("}"); return Stmt("block", children=out, line=start.line)
    def declaration(self, base=None):
        t = self.t
        base = base or self.base_type(); declarations = []
        while True:
            typ, name = self.declarator(base)
            if self.accept("="):
                initializer = self.initializer() if self.t.kind == "{" else self.expr(self.ASSIGN)
            else: initializer = Expr("zero", line=t.line)
            declarations.append(Stmt("decl", (name, typ), [initializer], t.line))
            if not self.accept(","): break
        return declarations[0] if len(declarations) == 1 else Stmt("decls", children=declarations, line=t.line)
    def expression_statement(self):
        if self.t.kind == ";": return Stmt("empty", line=self.t.line)
        e = self.expr()
        return Stmt("expr", children=[e], line=e.line)

    def statement(self):
        t = self.t
        if self.t.kind == "{": return self.block()
        if self.accept("typedef"):
            self.typedef(); return Stmt("empty", line=t.line)
        if self.tag_definition():
            base = self.define_tag()
            if self.accept(";"): return Stmt("empty", line=t.line)
            result = self.declaration(base); self.take(";"); return result
        if self.accept("do"):
            body = self.statement(); self.take("while"); self.take("(")
            cond = self.expr(); self.take(")"); self.take(";")
            return Stmt("do", children=[cond, body], line=t.line)
        if self.accept("switch"):
            self.take("("); key = self.expr(); self.take(")"); self.take("{")
            groups = []
            while self.t.kind != "}":
                if self.accept("case"): label = self.expr()
                else: self.take("default"); label = None
                self.take(":"); statements = []
                while self.t.kind not in ("case", "default", "}"): statements.append(self.statement())
                groups.append((label, statements))
            self.take("}")
            return Stmt("switch", groups, [key], t.line)
        if self.is_type_start():
            result = self.declaration(); self.take(";"); return result
        if self.accept("if"):
            self.take("("); cond = self.expr(); self.take(")"); yes = self.statement(); no = None
            if self.accept("else"):
                no = self.statement()
            return Stmt("if", children=[cond, yes, no], line=t.line)
        if self.accept("while"):
            self.take("("); cond = self.expr(); self.take(")"); return Stmt("while", children=[cond, self.statement()], line=t.line)
        if self.accept("for"):
            self.take("(")
            if self.is_type_start(): init = self.declaration()
            else: init = None if self.t.kind == ";" else self.expression_statement()
            self.take(";")
            cond = None if self.t.kind == ";" else self.expr()
            self.take(";")
            post = None if self.t.kind == ")" else self.expression_statement()
            self.take(")")
            return Stmt("for", children=[init, cond, post, self.statement()], line=t.line)
        if self.accept("break"):
            self.take(";"); return Stmt("break", line=t.line)
        if self.accept("continue"):
            self.take(";"); return Stmt("continue", line=t.line)
        if self.accept("return"):
            e = None if self.t.kind == ";" else self.expr(); self.take(";"); return Stmt("return", children=[e], line=t.line)
        result = self.expression_statement()
        self.take(";")
        return result

    # Higher numbers bind more tightly. Arguments and initializers start at
    # assignment precedence so their separating commas stay with the caller.
    ASSIGN = 2
    CONDITIONAL = 3
    PREFIX = 14
    PRE = {
        ",": 1, **dict.fromkeys(ASSIGNMENTS, ASSIGN), "?": CONDITIONAL,
        "||": 4, "&&": 5, "|": 6, "^": 7, "&": 8, "==": 9, "!=": 9,
        "<": 10, "<=": 10, ">": 10, ">=": 10, "<<": 11, ">>": 11,
        "+": 12, "-": 12, "*": 13, "/": 13, "%": 13,
    }

    def initializer(self):
        start = self.take("{")
        if self.t.kind == ".":
            pairs = []
            while True:
                self.take("."); key = self.name(); self.take("=")
                value = self.initializer() if self.t.kind == "{" else self.expr(self.ASSIGN)
                pairs.append((key, value))
                if not self.accept(",") or self.t.kind == "}": break
            self.take("}")
            return Expr("struct_init", children=pairs, line=start.line)
        items = []
        if self.t.kind != "}":
            while True:
                indices = []
                while self.accept("["):
                    indices.append(self.expr())
                    self.take("]")
                if indices: self.take("=")
                item = self.initializer() if self.t.kind == "{" else self.expr(self.ASSIGN)
                items.append(Expr("designated", indices, [item], item.line) if indices else item)
                if not self.accept(",") or self.t.kind == "}": break
        self.take("}")
        return Expr("list", children=items, line=start.line)
    def expr(self, minp=1):
        t = self.take()
        if t.kind == "-" and self.t.kind == "int" and self.t.value.lstrip("0") == "9223372036854775808":
            self.take(); e = Expr("literal", -9223372036854775808, line=t.line)
        elif t.kind in ("++", "--"):
            e = Expr("prefix", t.kind, [self.expr(self.PREFIX)], t.line)
        elif t.kind in ("!", "-", "+", "~"): e = Expr("unary", t.kind, [self.expr(self.PREFIX)], t.line)
        elif t.kind in ("&", "*"):
            e = Expr("address" if t.kind == "&" else "deref", children=[self.expr(self.PREFIX)], line=t.line)
        elif t.kind == "sizeof":
            if self.t.kind == "(" and (self.ts[self.i + 1].kind in ("const", "enum", "struct") or
                    (self.ts[self.i + 1].kind == "id" and self.ts[self.i + 1].value in self.known_types)):
                self.take("(")
                ty, _ = self.declarator(abstract=True)
                self.take(")")
                e = Expr("sizeof", ty, line=t.line)
            else:
                e = Expr("sizeof", children=[self.expr(self.PREFIX)], line=t.line)
        elif t.kind == "NULL": e = Expr("null", line=t.line)
        elif t.kind in ("alloc", "free"):
            self.take("(")
            e = (Expr("alloc", self.typ(), line=t.line) if t.kind == "alloc"
                 else Expr("free", children=[self.expr(self.ASSIGN)], line=t.line))
            self.take(")")
        elif t.kind == "(":
            if self.is_type_start():
                ty, _ = self.declarator(abstract=True); self.take(")")
                if self.t.kind == "{": e = Expr("compound_literal", ty, [self.initializer()], t.line)
                else: e = Expr("cast", ty, [self.expr(self.PREFIX)], t.line)
            else:
                e = self.expr(); self.take(")")
        elif t.kind == "real":
            kind = "float" if t.value[-1] in "fF" else "double"
            e = Expr("literal", real_value(t.value.rstrip("fF"), kind), line=t.line, precision=kind)
        elif t.kind == "int" and t.value.lower().startswith("0x"):
            e = Expr("literal", Interpreter.checked(int(t.value, 16)), line=t.line)
        elif t.kind == "int":
            digits = t.value.lstrip("0") or "0"
            if len(digits)>19 or len(digits)==19 and digits>"9223372036854775807": raise AgError(f"{t.line}:{t.col}: integer literal out of range")
            e = Expr("literal", int(digits), line=t.line)
        elif t.kind == "character": e = Expr("literal", t.value[0], line=t.line)
        elif t.kind == "string":
            parts = [t.value]
            while self.t.kind == "string": parts.append(self.take().value)
            e = Expr("string", b"".join(parts) + b"\0", line=t.line)
        elif t.kind in ("true", "false"): e = Expr("literal", t.kind == "true", line=t.line)
        elif t.kind == "id":
            e = (Expr("literal", self.enums[t.value], line=t.line) if t.value in self.enums
                 else Expr("name", t.value, line=t.line))
        else: raise AgError(f"{t.line}:{t.col}: expected expression")
        while True:
            if self.accept("("):
                args = []
                if self.t.kind != ")":
                    while True:
                        args.append(self.expr(self.ASSIGN))
                        if not self.accept(","): break
                self.take(")"); e = Expr("call", e, args, e.line); continue
            if self.accept("."):
                e = Expr("field", self.name(), [e], e.line); continue
            if self.accept("->"):
                e = Expr("field", self.name(), [Expr("deref", children=[e], line=e.line)], e.line); continue
            if self.accept("["):
                idx=self.expr(); self.take("]"); e=Expr("index", children=[e,idx], line=e.line); continue
            if self.t.kind in ("++", "--"):
                op = self.take()
                e = Expr("postfix", op.kind, [e], op.line)
                continue
            prec = self.PRE.get(self.t.kind, 0)
            if prec < minp: break
            op = self.take()
            if op.kind == "?":
                yes = self.expr()
                self.take(":")
                no = self.expr(self.CONDITIONAL)
                e = Expr("conditional", children=[e, yes, no], line=op.line)
            elif op.kind in ASSIGNMENTS:
                e = Expr("assign", op.kind, [e, self.expr(prec)], op.line)
            else:
                kind = "comma" if op.kind == "," else "binary"
                e = Expr(kind, op.kind, [e, self.expr(prec + 1)], op.line)
        return e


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


class Interpreter:
    def __init__(self, vm):
        self.vm = vm
        self.structs = vm.program._structs
        self.functions = vm._functions
        self.steps = self.depth = self.allocated = 0

    def size(self, value):
        # Count owned slots and UTF-8 bytes, never follow pointer edges.
        self.tick(1)
        if isinstance(value, tuple): return 1 + sum(self.size(v) for v in value[1].values())
        if isinstance(value, list): return 1 + sum(self.size(v) for v in value)
        return 1

    @staticmethod
    def leave_scope(env):
        for cell in env.pop().values(): cell.release()
    def zero_value(self, ty):
        if ty.name in REAL: return 0.0
        if ty.name == "int": return 0
        if ty.name == "bool": return False
        if ty.name == "char": return 0
        if ty.name == "Array":
            self.allocate(ty.length)
            return [self.zero_value(ty.element) for _ in range(ty.length)]
        if ty.name == "Pointer": return None
        fields = self.structs[ty.name]
        self.allocate(len(fields))
        return (ty.name, {key: self.zero_value(field) for key, field in fields.items()})
    def tick(self, line):
        self.steps += 1
        if self.steps > 1_000_000: raise AgError(f"line {line}: execution limit exceeded")
    def allocate(self, size):
        self.allocated += size
        self.steps += size
        if size > 1_000_000 or self.allocated > 8_000_000 or self.steps > 1_000_000:
            raise AgError("resource limit exceeded: aggregate allocation or execution work")
    def c_bytes(self, pointer):
        if pointer is None: raise AgError("null string pointer")
        data = bytearray()
        for i in range(pointer.remaining()):
            value = self.load(pointer.offset(i))
            if value == 0: return bytes(data)
            data.append(value)
        raise AgError("unterminated character buffer")

    def literal_location(self, data):
        if data not in self.vm._literals:
            self.allocate(len(data))
            self.vm._literals[data] = self.vm._memory.create(data, "literal", len(data))
        return Location(self.vm._literals[data])

    def call(self, function_id: int, args):
        if function_id not in self.functions: raise AgError(f"unbound function ID {function_id}")
        function = self.functions[function_id]
        name, rt, params, body = function.name, function.returns, function.params, function.body
        if len(args) != len(params): raise AgError(f"{name} expects {len(params)} arguments")
        if function.builtin:
            a = self.c_bytes(args[0])
            if name == "strlen": return len(a)
            b = self.c_bytes(args[1])
            return (a > b) - (a < b)
        for (ty, _), value in zip(params, args): self.check_value(ty, value)
        if function.implementation is not None:
            try:
                result = function.implementation(*(self.host_value(ty, value) for (ty, _), value in zip(params, args)))
            except AgError:
                raise
            except Exception as exc:
                raise AgError(f"host function {name} failed ({type(exc).__name__})") from exc
            return self.language_value(rt, result, f"host function {name} result")
        if body is None: raise AgError(f"function {name} has no implementation")
        env=[{}]
        if self.depth >= 64: raise AgError("resource limit exceeded: maximum call depth (64)")
        for (_,pn), val in zip(params,args): env[0][pn]=Cell(val)
        self.depth += 1
        try:
            return self.call_body(name, rt, body, env)
        except AgError as exc:
            origin = f" ({function.library}.h)" if function.library else ""
            raise AgError(f"{exc}\n  in {name}(){origin}") from None
        finally:
            self.depth -= 1
            self.leave_scope(env)
    def call_body(self, name, rt, body, env):
        try: self.exec(body,env)
        except Return as r:
            if rt.name == "void":
                if r.value is not None: raise AgError(f"void function {name} cannot return a value")
            else: self.check_value(rt,r.value)
            return r.value
        if rt.name != "void": raise AgError(f"function {name} did not return a value")
        return None
    def eval(self,e,env):
        try:
            value = self.eval_inner(e,env)
            if e.op == "binary" and e.precision in REAL: return real_value(value, e.precision)
            return value
        except AgError as exc:
            if str(exc).startswith("line "): raise
            raise AgError(f"line {e.line}: {exc}") from None
    def eval_inner(self,e,env):
        self.tick(e.line)
        if e.op == "literal": return e.value
        if e.op == "string": return self.literal_location(e.value).cell.value
        if e.op == "char_init":
            data, length = e.value
            self.allocate(length)
            return list(data[:length]) + [0] * max(0, length - len(data))
        if e.op == "zero": return self.zero_value(e.value)
        if e.op in ("convert", "cast"):
            return self.convert_value(self.eval(e.children[0], env), e.value.name)
        if e.op == "name":
            for scope in reversed(env):
                if e.value in scope: return scope[e.value].value
            raise AgError(f"line {e.line}: unknown variable {e.value}")
        if e.op == "null": return None
        if e.op == "decay":
            base = self.location(e.children[0], env)
            self.load(base)
            return Location(base.cell, (*base.path, 0), e.value)
        if e.op == "address":
            target = e.children[0]
            if target.op in ("index", "pointer_index"):
                base, index = target.children
                if target.op == "index":
                    array = self.location(base, env)
                    self.load(array)  # An enclosing row must exist.
                    pointer = Location(array.cell, (*array.path, 0), target.value)
                else:
                    pointer = self.eval(base, env)
                    if pointer is None: raise AgError("null pointer arithmetic")
                return pointer.offset(self.eval(index, env), arithmetic=True)
            location = self.location(target, env)
            self.load(location)
            return location
        if e.op in ("deref", "pointer_index"): return self.load(self.location(e, env))
        if e.op == "alloc":
            self.allocate(1)
            value = self.zero_value(e.value)
            return Location(self.vm._memory.create(value, "aglang", self.size(value)))
        if e.op == "free":
            pointer = self.eval(e.children[0], env)
            if pointer is None: return None
            if pointer.cell.owner != "aglang" or pointer.path: raise AgError("free requires a heap base pointer")
            if not pointer.cell.alive: raise AgError("double free")
            self.vm._memory.release(pointer.cell)
            return None
        if e.op == "array_init":
            values = self.zero_value(e.value)
            for path, item in e.children:
                dest = values
                for index in path[:-1]:
                    self.tick(e.line)
                    dest = dest[index]
                dest[path[-1]] = self.eval(item, env)
            return values
        if e.op == "compound_literal":
            if e.value.name == "Array": return self.load(self.location(e, env))
            return self.eval(e.children[0], env)
        if e.op == "struct_init":
            if e.value not in self.structs: raise AgError(f"unknown structure {e.value}")
            self.allocate(len(e.children))
            vals={k:self.eval(v,env) for k,v in e.children}
            fields=self.structs[e.value]
            self.allocate(len(fields) - len(vals))
            for key, ty in fields.items():
                if key not in vals: vals[key] = self.zero_value(ty)
            return (e.value, vals)
        if e.op == "field":
            obj=self.eval(e.children[0],env)
            fields = obj[1] if isinstance(obj, tuple) and len(obj)==2 else None
            if fields is None: raise AgError("field access on non-structure")
            if e.value not in fields: raise AgError(f"unknown field {e.value}")
            return fields[e.value]
        if e.op == "index":
            vals=self.eval(e.children[0],env); idx=self.eval(e.children[1],env)
            if not isinstance(idx,int) or isinstance(idx,bool): raise AgError("array index must be int")
            if not isinstance(vals,(list, bytes)) or idx<0 or idx>=len(vals): raise AgError("array index out of range")
            return vals[idx]
        if e.op == "call":
            if e.function_id is None: raise AgError("unbound function call")
            return self.call(e.function_id,[self.eval(x,env) for x in e.children])
        if e.op in ("assign", "prefix", "postfix"): return self.write_expression(e, env)
        if e.op == "comma":
            self.eval(e.children[0], env)
            return self.eval(e.children[1], env)
        if e.op == "conditional":
            cond, yes, no = e.children
            return self.eval(yes if self.require_bool(self.eval(cond, env)) else no, env)
        if e.op == "unary":
            v=self.eval(e.children[0],env)
            if e.value == "!":
                if not isinstance(v,bool): raise AgError("! expects bool")
                return not v
            if type(v) is float: return -v if e.value == "-" else v
            return self.integer_unary(e.value, v)
        if e.op == "binary":
            a=self.eval(e.children[0],env); op=e.value
            if op=="&&":
                if not isinstance(a,bool): raise AgError("&& expects bool")
                return a and self.require_bool(self.eval(e.children[1],env))
            if op=="||":
                if not isinstance(a,bool): raise AgError("|| expects bool")
                return a or self.require_bool(self.eval(e.children[1],env))
            b=self.eval(e.children[1],env)
            if op in ("==","!="):
                if type(a)!=type(b) and a is not None and b is not None:
                    raise AgError("equality operands must have matching types")
                ans=a==b
                return ans if op=="==" else not ans
            if isinstance(a, Location) and isinstance(b, Location):
                d = a.distance(b)
                return {"-": d, "<": d < 0, "<=": d <= 0, ">": d > 0, ">=": d >= 0}[op]
            if isinstance(b, Location) and op == "+": a, b = b, a
            if isinstance(a, Location) and type(b) is int:
                return a.offset(b if op == "+" else -b, arithmetic=True)
            if a is None or b is None: raise AgError("null pointer arithmetic")
            if op in INTEGER_OPS: return self.arithmetic(op, a, b)
            return {"<":lambda:a<b,"<=":lambda:a<=b,">":lambda:a>b,">=":lambda:a>=b}[op]()
        raise AgError(f"unsupported expression {e.op}")
    @staticmethod
    def convert_value(value, kind):
        if kind == "void": return None
        if kind == "bool": return bool(value)
        if kind in REAL: return real_value(value, kind)
        if kind == "int": return Interpreter.checked(int(value))
        if kind == "char": return int(value) & 255
        return value

    @staticmethod
    def integer_unary(op, value):
        if op == "+": return value
        if op == "~": return ~value
        return Interpreter.checked(-value)

    @staticmethod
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
            return Interpreter.checked(a << b) if op == "<<" else a >> b
        if op=="+": return Interpreter.checked(a+b)
        if op=="-": return Interpreter.checked(a-b)
        if op=="*": return Interpreter.checked(a*b)
        if op in ("/","%"):
            if b==0: raise AgError("division by zero")
            if a == -9223372036854775808 and b == -1: raise AgError("integer overflow")
            q=abs(a)//abs(b) * (-1 if (a<0) != (b<0) else 1)
            return q if op=="/" else a-q*b
    @staticmethod
    def checked(v):
        if v < -9223372036854775808 or v > 9223372036854775807: raise AgError("integer overflow")
        return v
    @staticmethod
    def require_bool(v):
        if not isinstance(v,bool): raise AgError("condition must be bool")
        return v
    def location(self, e, env):
        self.tick(e.line)
        if e.op == "string": return self.literal_location(e.value)
        if e.op == "compound_literal" and e.value.name == "Array":
            value = self.eval(e.children[0], env)
            # One object per literal site in each active block invocation.
            cell = env[-1].setdefault(id(e), Cell(value))
            cell.value = value
            return Location(cell)
        if e.op == "name":
            for scope in reversed(env):
                if e.value in scope: return Location(scope[e.value])
            raise AgError(f"unknown variable {e.value}")
        if e.op in ("deref", "pointer_index"):
            pointer = self.eval(e.children[0], env)
            if pointer is None: raise AgError(f"line {e.line}: null pointer dereference")
            if e.op == "pointer_index":
                target = pointer.offset(self.eval(e.children[1], env), arithmetic=True)
                if not target.remaining(): raise AgError("pointer index out of range")
                return target
            return pointer
        if e.op in ("field", "index"):
            base = self.location(e.children[0], env)
            key = e.value if e.op == "field" else self.eval(e.children[1], env)
            return Location(base.cell, (*base.path, key), e.value if e.op == "index" else None)
        raise AgError("invalid assignment target")
    def walk_location(self, location):
        if not location.cell.alive: raise AgError("dangling pointer dereference")
        value = location.cell.value
        parents = []
        for key in location.path:
            self.tick(1)
            parents.append((value, key))
            if isinstance(key, int):
                if not 0 <= key < len(value): raise AgError("array index out of range")
                value = value[key]
            else:
                value = value[1][key]
        return value, parents
    def load(self, location):
        return self.walk_location(location)[0]
    def store(self, location, value):
        if location.cell.owner == "literal": raise AgError("cannot modify read-only string literal")
        old, parents = self.walk_location(location)
        cell = location.cell
        delta = self.size(value) - self.size(old) if cell.owner != "stack" else 0
        # Host buffers and standalone local arrays have unique outer storage.
        # Only structure copies can share an embedded array by value.
        buffer = cell.owner == "python" or (cell.owner == "stack" and isinstance(cell.value, list) and bool(parents))
        if buffer: parents.pop(0)
        # Rebuild the path instead of mutating aggregates shared by value copies.
        for parent, key in reversed(parents):
            if isinstance(key, int):
                self.allocate(len(parent))
                items = parent.copy(); items[key] = value; value = items
            else:
                self.allocate(len(parent[1]))
                fields = parent[1].copy(); fields[key] = value; value = (parent[0], fields)
        if delta: self.vm._memory.charge(cell, delta)
        if buffer: cell.value[location.path[0]] = value
        else: cell.value = value
    def write_expression(self, e, env):
        # Resolve the destination once, even if the index or pointer has effects.
        location = self.location(e.children[0], env)
        if e.value == "=":
            value = self.eval(e.children[1], env)
        else:
            old = self.load(location)
            if e.op == "assign":
                op, rhs = e.value[:-1], self.eval(e.children[1], env)
            else:
                op, rhs = e.value[0], 1
            if old is None: raise AgError("null pointer arithmetic")
            if isinstance(old, Location):
                value = old.offset(rhs if op == "+" else -rhs, arithmetic=True)
            else:
                if e.precision in REAL:
                    old = real_value(old, e.precision)
                    rhs = real_value(rhs, e.precision)
                value = self.arithmetic(op, old, rhs)
                if e.precision in REAL: value = real_value(value, e.precision)
                value = self.convert_value(value, e.numeric_target)
        self.store(location, value)
        return old if e.op == "postfix" else value

    def exec_scope(self, s, env):
        env.append({})
        try: self.exec(s, env)
        finally: self.leave_scope(env)
    def exec(self,s,env):
        self.tick(s.line)
        if s.op=="block":
            env.append({})
            try:
                for x in s.children: self.exec(x,env)
            finally: self.leave_scope(env)
        elif s.op == "decls":
            for decl in s.children: self.exec(decl, env)
        elif s.op == "do":
            while True:
                try: self.exec_scope(s.children[1], env)
                except Continue: pass
                except Break: break
                if not self.eval(s.children[0], env): break
        elif s.op == "switch":
            key = self.eval(s.children[0], env)
            labels, body = s.value
            start = labels.get(key, labels.get(None, len(body)))
            env.append({})
            try:
                for i in range(start, len(body)): self.exec(body[i], env)
            except Break: pass
            finally: self.leave_scope(env)
        elif s.op=="decl":
            name,ty=s.value; v=self.eval(s.children[0],env)
            self.check_value(ty,v)
            if name in env[-1]: raise AgError(f"duplicate name {name}")
            env[-1][name]=Cell(v)
        elif s.op == "empty": return
        elif s.op=="expr": self.eval(s.children[0],env)
        elif s.op=="return": raise Return(None if s.children[0] is None else self.eval(s.children[0],env))
        elif s.op=="if":
            if self.require_bool(self.eval(s.children[0],env)): self.exec_scope(s.children[1],env)
            elif s.children[2] is not None: self.exec_scope(s.children[2],env)
        elif s.op=="while":
            while self.require_bool(self.eval(s.children[0],env)):
                try: self.exec_scope(s.children[1],env)
                except Continue: continue
                except Break: break
        elif s.op=="for":
            init, cond, post, body = s.children
            env.append({})
            try:
                if init is not None: self.exec(init, env)
                while cond is None or self.require_bool(self.eval(cond, env)):
                    try: self.exec_scope(body, env)
                    except Break: break
                    except Continue: pass
                    if post is not None: self.exec(post, env)
            finally: self.leave_scope(env)
        elif s.op=="break": raise Break()
        elif s.op=="continue": raise Continue()
    def check_value(self,ty,v):
        valid = {"int":lambda:isinstance(v,int) and not isinstance(v,bool),"bool":lambda:isinstance(v,bool),"char":lambda:type(v) is int and 0 <= v <= 255}
        if ty.name in REAL and type(v) is not float: raise AgError(f"expected {ty}")
        if ty.name in valid and not valid[ty.name](): raise AgError(f"expected {ty}")
        if ty.name == "int": self.checked(v)
        if ty.name == "void" and v is not None: raise AgError("expected void")
        if ty.name == "Pointer" and v is not None and not isinstance(v, Location): raise AgError(f"expected {ty}")
        if ty.name=="Array":
            if not isinstance(v,list) or len(v) != ty.length: raise AgError(f"expected {ty}")
            for x in v:
                self.tick(1)
                self.check_value(ty.element,x)
        if ty.name in self.structs:
            if not (isinstance(v,tuple) and len(v)==2 and v[0]==ty.name and isinstance(v[1],dict)):
                raise AgError(f"expected {ty}")
            if set(v[1]) != set(self.structs[ty.name]): raise AgError(f"invalid fields for {ty}")
            for field, field_type in self.structs[ty.name].items():
                self.tick(1); self.check_value(field_type,v[1][field])
    def host_value(self, ty, value):
        self.tick(1)
        if ty.name == "Pointer" and value is not None:
            value.remaining()
            return AgRef._create(self.vm, value, ty.element)
        if isinstance(value, tuple):
            self.allocate(len(value[1]))
            return {key: self.host_value(self.structs[ty.name][key], item) for key, item in value[1].items()}
        if isinstance(value, list):
            self.allocate(len(value))
            return [self.host_value(ty.element, item) for item in value]
        return value
    def language_value(self, ty, value, path):
        self.tick(1)
        if ty.name == "Pointer":
            if value is None: return None
            if not isinstance(value, AgRef) or not ty.element.accepts_target(value.type):
                raise AgError(f"{path}: expected AgRef to {ty.element} or None")
            return self.vm._location(value)
        if ty.name in self.structs:
            fields = self.structs[ty.name]
            if type(value) is not dict:
                raise AgError(f"{path}: expected {ty} dictionary")
            if len(value) != len(fields) or any(type(key) is not str or key not in fields for key in value):
                raise AgError(f"{path}: invalid fields for {ty}")
            self.allocate(len(fields))
            return (ty.name, {key: self.language_value(field, value[key], f"{path}.{key}")
                              for key, field in fields.items()})
        if ty.name == "Array" and type(value) is list:
            if len(value) != ty.length: raise AgError(f"{path}: expected {ty}")
            self.allocate(len(value))
            return [self.language_value(ty.element, item, f"{path}[{i}]") for i, item in enumerate(value)]
        if ty.name in REAL and type(value) in (int, float): return real_value(value, ty.name)
        expected = {"int": int, "bool": bool, "char": int, "void": type(None)}
        if type(value) is expected.get(ty.name):
            if ty.name == "char" and not 0 <= value <= 255:
                raise AgError(f"{path}: char must be in 0..255")
            elif ty.name == "int" and not -(2**63) <= value < 2**63:
                raise AgError(f"{path}: integer overflow")
            return value
        raise AgError(f"{path}: expected {ty}")

class Return(Exception):
    def __init__(self,value): self.value=value


class Break(Exception):
    pass


class Continue(Exception):
    pass


class Checker:
    """Static validation pass; execution is only started after this succeeds."""
    def __init__(self, structs, funcs):
        self.library = None
        self.visible_funcs, self.visible_structs = set(), set()
        self.structs, self.funcs = structs, funcs; self.line = 1; self.loop_depth = 0; self.switch_depth = 0; self.sizes = {}
    def constant(self, e, env):
        self.line = e.line
        if e.op == "cast" and e.value.name in INTEGRAL:
            child = e.children[0]
            value = child.value if child.op == "literal" else self.constant(child, env)
            return int(Interpreter.convert_value(value, e.value.name))
        if e.op == "sizeof": self.expr(e, env)
        if e.op == "literal" and type(e.value) is int: return e.value
        if e.op == "unary" and e.value in ("+", "-", "~"):
            return Interpreter.integer_unary(e.value, self.constant(e.children[0], env))
        if e.op == "binary" and e.value in INTEGER_OPS:
            return Interpreter.arithmetic(e.value, *(self.constant(x, env) for x in e.children))
        raise AgError("expected an integer constant expression")

    def resolve(self, ty, env, *, incomplete=False):
        if isinstance(ty, AgType) and ty.name in ("Array", "Pointer"):
            element = self.resolve(ty.element, env)
            length = self.constant(ty.length, env) if isinstance(ty.length, Expr) else ty.length
            ty = replace(ty, element=element, length=length)
            if incomplete and ty.name == "Array" and length is None: return ty
        self.type_exists(ty)
        return ty

    def parameter_type(self, ty, env):
        fixed = ty.name == "Array" and ty.const
        if fixed: ty = replace(ty, const=False)
        ty = self.resolve(ty, env, incomplete=True)
        if ty.name == "Array": return AgType.pointer(ty.element, const=fixed)
        return ty

    def check(self):
        self.visible_funcs, self.visible_structs = set(), set()
        for name, fields in self.structs.items():
            for key, ty in fields.items(): fields[key] = self.resolve(ty, [])
            self.visible_structs.add(name)
        for name, function in self.funcs.items():
            if function.builtin: continue
            rt, params, body = function.returns, function.params, function.body
            if body is None:
                if not callable(function.implementation): raise AgError(f"host function {name} must be callable")
                self.type_exists(rt, allow_void=True)
                if rt.name == "Array": raise AgError("functions cannot return arrays")
                for ty, _ in params:
                    self.type_exists(ty)
                    if ty.name == "Array": raise AgError("use Pointer for host array parameters")
                continue
            self.library = function.library
            self.line = body.line
            self.visible_funcs, self.visible_structs = body.value
            self.type_exists(rt, allow_void=True)
            if rt.name == "Array": raise AgError("functions cannot return arrays")
            env = [{}]
            resolved = []
            for ty, pn in params:
                ty = self.parameter_type(ty, env)
                resolved.append((ty, pn))
                env[0][pn] = ty
            self.funcs[name] = replace(function, params=tuple(resolved))
            if len(env[0]) != len(params): raise AgError(f"duplicate parameter in {name}")
            for ty,pn in resolved:
                if pn in self.funcs or pn in self.structs:
                    raise AgError(f"parameter {pn} hides a global name")
        # All parameter types must be resolved before a prototype can be called.
        for function in self.funcs.values():
            body = function.body
            if body is None: continue
            name, rt = function.name, function.returns
            self.library = function.library
            self.visible_funcs, self.visible_structs = body.value
            env = [{pn: ty for ty, pn in function.params}]
            for statement in body.children: self.stmt(statement, env, rt)
            if rt.name != "void" and not self.returns(body): raise AgError(f"function {name} may not return {rt}")
    def type_exists(self, ty, allow_void=False):
        if not isinstance(ty, AgType): raise AgError("expected an AgType declaration")
        if type(ty.const) is not bool: raise AgError("const must be bool")
        if ty.const and ty.name == "Array": raise AgError("qualify the array element type")
        if ty.name == "Array":
            if type(ty.length) is not int or not 1 <= ty.length <= 1_000_000:
                raise AgError("expected a positive fixed array length")
        elif ty.length is not None: raise AgError("only arrays have a length")
        if ty.name == "void" and allow_void and ty.element is None: return
        if ty.name not in ("int","bool","char","float","double", "Array", "Pointer") and ty.name not in self.structs: raise AgError(f"unknown type {ty}")
        if ty.name in ("Array", "Pointer"):
            if ty.element is None: raise AgError(f"invalid compound type {ty}")
            self.type_exists(ty.element)
        elif ty.element is not None:
            raise AgError(f"unexpected element type on {ty}")
    def boundary_type(self, ty, allow_void=False):
        self.type_exists(ty, allow_void)
        seen = set()

        def visit(value_type):
            if value_type.name == "Array":
                visit(value_type.element)
            elif value_type.name in self.structs and value_type.name not in seen:
                seen.add(value_type.name)
                for field in self.structs[value_type.name].values(): visit(field)
            elif value_type.name not in self.structs and value_type.name not in ("int", "bool", "char", "float", "double", "void"):
                raise AgError(f"type {value_type} cannot cross the Python boundary")

        visit(ty)
    def returns(self,s):
        if s.op == "switch":
            labels, body = s.value
            if None not in labels: return False
            guaranteed = False
            entries = set(labels.values())
            if len(body) in entries: return False
            for index in reversed(range(len(body))):
                stmt = body[index]
                if self.returns(stmt): guaranteed = True
                elif stmt.op in ("break", "continue", "if", "block"): guaranteed = False
                if index in entries and not guaranteed: return False
            return True
        if s.op == "do": return self.returns(s.children[1])
        return (s.op=="return" or
                s.op=="block" and any(self.returns(x) for x in s.children) or
                s.op=="if" and s.children[2] is not None and self.returns(s.children[1]) and self.returns(s.children[2]))
    def scoped_stmt(self, s, env, rt):
        env.append({})
        self.stmt(s, env, rt)
        env.pop()
    def stmt(self,s,env,rt):
        self.line = s.line
        if s.op=="block":
            env.append({})
            for x in s.children: self.stmt(x,env,rt)
            env.pop()
        elif s.op == "decls":
            for decl in s.children: self.stmt(decl, env, rt)
        elif s.op == "switch":
            self.integer_expr(s.children[0], env)
            labels, body = {}, []
            env.append({}); self.switch_depth += 1
            for label, statements in s.value:
                key = self.constant(label, env) if label is not None else None
                if key in labels: raise AgError("duplicate case or default")
                labels[key] = len(body)
                for stmt in statements:
                    if stmt.op in ("decl", "decls"): raise AgError("wrap switch declarations in a block")
                    self.stmt(stmt, env, rt); body.append(stmt)
            self.switch_depth -= 1; env.pop()
            s.value = labels, body
        elif s.op=="decl":
            n, t = s.value
            t = self.initialize(t, s.children[0], env)
            s.value = (n, t)
            if n in env[-1] or n in self.funcs or n in self.structs: raise AgError(f"line {s.line}: duplicate or shadowed name {n}")
            env[-1][n] = t
        elif s.op == "empty": return
        elif s.op=="expr": self.expr(s.children[0],env)
        elif s.op=="return":
            result = s.children[0]
            actual=AgType("void") if result is None else self.expr_expected(result, rt, env)
            if rt.name == "void" and result is not None: raise AgError(f"line {s.line}: void return must not have a value")
            if rt.name == "Pointer" and result is not None:
                self.check_return_address(result)
            self.same(rt,actual,s.line)
        elif s.op=="if":
            self.condition(s.children[0], env)
            self.scoped_stmt(s.children[1], env, rt)
            if s.children[2] is not None: self.scoped_stmt(s.children[2], env, rt)
        elif s.op in ("while", "do"):
            self.condition(s.children[0], env)
            self.loop_depth += 1
            self.scoped_stmt(s.children[1], env, rt)
            self.loop_depth -= 1
        elif s.op=="for":
            env.append({})
            init, cond, post, body = s.children
            if init is not None: self.stmt(init, env, rt)
            if cond is not None: self.condition(cond, env)
            self.loop_depth += 1
            self.scoped_stmt(body, env, rt)
            self.loop_depth -= 1
            if post is not None: self.stmt(post, env, rt)
            env.pop()
        elif s.op in ("break", "continue"):
            if s.op == "break" and self.switch_depth: return
            if self.loop_depth == 0: raise AgError(f"line {s.line}: {s.op} outside loop")
    def check_return_address(self, e):
        if e.op == "conditional":
            for branch in e.children[1:]: self.check_return_address(branch)
        elif e.op == "comma" or (e.op == "assign" and e.value == "="):
            self.check_return_address(e.children[1])
        elif e.op in ("address", "decay"):
            target = e.children[0]
            while target.op in ("field", "index"): target = target.children[0]
            if target.op == "compound_literal": raise AgError("cannot return address of local compound literal")
            if target.op == "name": raise AgError(f"line {e.line}: cannot return address of local {target.value}")

    def same(self,a,b,line):
        a, b = a.qualified(False), b.qualified(False)
        if a.name == b.name == "Pointer":
            if a.element.accepts_target(b.element): return
            if b.element.accepts_target(a.element):
                raise AgError(f"line {line}: cannot discard const from immutable target {b}")
        if a.name == "int" and b.name == "char": return
        if a.name == "Pointer" and b.name == "Null": return
        if a!=b: raise AgError(f"line {line}: expected {a}, got {b}")
    def initialize(self, ty, item, env):
        ty = self.resolve(ty, env, incomplete=True)
        if item.op == "zero":
            self.type_exists(ty); item.value = ty
            return ty
        actual = self.expr_expected(item, ty, env)
        if ty.name == "Array" and ty.length is None:
            self.type_exists(actual)
            return actual
        self.same(ty, actual, item.line)
        return ty

    def array_initializer(self, e, ty, env):
        if ty.element.name == "char":
            if e.op == "list" and len(e.children) == 1 and e.children[0].op == "string":
                e.op, e.value, e.children = "string", e.children[0].value, None
            if e.op == "string":
                if ty.length is None: ty = AgType("Array", ty.element, len(e.value))
                if len(e.value) - 1 > ty.length: raise AgError("string initializer too long")
                e.op, e.value = "char_init", (e.value, ty.length)
                return ty
        if e.op != "list": raise AgError("array initialization requires braces")

        # A cursor counts scalar slots in row-major order. Each explicit
        # brace group consumes a complete subarray, including its padding.
        levels = []
        base = ty
        while base.name == "Array":
            levels.append(base)
            base = base.element
        strides = [1] * len(levels)
        for i in range(len(levels) - 2, -1, -1):
            strides[i] = strides[i + 1] * levels[i + 1].length
        cursor = extent = 0
        writes = []
        for item in e.children:
            depth = 1
            if item.op == "designated":
                depth = len(item.value)
                if depth > len(levels): raise AgError("too many array designators")
                cursor = 0
                for index, level, stride in zip(item.value, levels, strides):
                    pos = self.constant(index, env)
                    if not 0 <= pos < (level.length or 1_000_000):
                        raise AgError("array designator out of range")
                    cursor += pos * stride
                item = item.children[0]
            if cursor >= (ty.length or 1_000_000) * strides[0]:
                raise AgError("too many array initializers")
            path = []
            offset = cursor
            for level, stride in zip(levels, strides):
                index, offset = divmod(offset, stride)
                path.append(index)
                target = level.element
                if len(path) < depth or offset: continue
                if target.name != "Array" or item.op == "list": break
                if item.op == "string" and target.element.name == "char": break
            self.same(target, self.expr_expected(item, target, env), item.line)
            writes.append((path, item))
            cursor += stride
            extent = max(extent, path[0] + 1)
        if ty.length is None:
            if not extent: raise AgError("cannot infer array length from empty initializer")
            ty = AgType("Array", ty.element, extent)
        e.op, e.value, e.children = "array_init", ty, writes
        return ty

    @staticmethod
    def coerce(e, actual, target):
        if actual.name == target.name: return target
        if not ((actual.name in NUMERIC and target.name in NUMERIC) or
                (target.name == "bool" and actual.name in ("Pointer", "Null"))):
            raise AgError(f"line {e.line}: cannot convert {actual} to {target}")
        child = replace(e)
        e.op, e.children, e.value, e.precision = "convert", [child], target, None
        return target

    def condition(self, e, env):
        return self.coerce(e, self.converted(e, env), AgType.bool())

    def integer_expr(self, e, env):
        actual = self.expr(e, env)
        if actual.name not in INTEGRAL: raise AgError("expected integer expression")
        return self.coerce(e, actual, AgType.int())

    def common_numeric(self, left, right, a, b):
        kinds = {a.name, b.name}
        ty = AgType("double" if "double" in kinds else "float" if "float" in kinds else "int")
        self.coerce(left, a, ty); self.coerce(right, b, ty)
        return ty

    def expr_expected(self, e, expected, env):
        if e.op == "list" and expected.name in self.structs:
            keys = list(self.structs[expected.name])
            if len(e.children) > len(keys): raise AgError("too many structure initializers")
            if (len(e.children) == 1 and e.children[0].op == "literal" and
                    type(e.children[0].value) is int and e.children[0].value == 0):
                e.children = []
            e.op, e.children = "struct_init", list(zip(keys, e.children))
        if e.op == "struct_init":
            if expected.name not in self.structs: raise AgError("initializer requires a structure type")
            e.value = expected.name
        if expected.name == "Array": return self.array_initializer(e, expected, env)
        actual = self.converted(e, env) if expected.name in ("Pointer", "bool") else self.expr(e, env)
        if expected.name in NUMERIC: return self.coerce(e, actual, expected)
        return actual

    def converted(self, e, env):
        ty = self.expr(e, env)
        if ty.name != "Array": return ty
        self.lvalue(e, env, e.line, address=True)
        base = replace(e)
        e.op, e.value, e.children = "decay", ty.length, [base]
        return AgType("Pointer", ty.element)

    def sizeof(self, ty):
        if ty.name == "Array":
            if type(ty.length) is not int: raise AgError("sizeof requires a complete type")
            size = ty.length * self.sizeof(ty.element)
        elif ty.name in self.structs:
            if ty.name not in self.sizes:
                self.sizes[ty.name] = sum(self.sizeof(t) for t in self.structs[ty.name].values()) or 1
            size = self.sizes[ty.name]
        elif ty.name in ("bool", "char"): size = 1
        elif ty.name == "float": size = 4
        elif ty.name in ("Pointer", "int", "Null", "double"): size = 8
        else: raise AgError("sizeof requires a value type")
        if size >= 2**63: raise AgError("sizeof overflow")
        return size

    def lvalue(self, e, env, line, *, address=False):
        if e.op == "compound_literal" and e.value.name == "Array": return self.expr(e, env)
        if e.op == "string" and address: return self.expr(e, env)
        if e.op == "name":
            for scope in reversed(env):
                if e.value in scope: return scope[e.value]
            raise AgError(f"line {line}: unknown variable {e.value}")
        if e.op == "field":
            base = self.lvalue(e.children[0], env, line, address=address)
            if base.name not in self.structs or e.value not in self.structs[base.name]:
                raise AgError(f"line {line}: unknown field {e.value} on {base}")
            return base.member(self.structs[base.name][e.value])
        if e.op == "index":
            base_type = self.expr(e.children[0], env)
            if base_type.name == "Pointer":
                self.integer_expr(e.children[1], env)
                e.op = "pointer_index"
                return base_type.element
            base = self.lvalue(e.children[0], env, line, address=address)
            e.value = base.length
            self.integer_expr(e.children[1], env)
            if base.name != "Array": raise AgError(f"line {line}: indexing requires an array")
            return base.element
        if e.op in ("deref", "pointer_index"): return self.expr(e, env)
        raise AgError(f"line {line}: target must be a variable, field, array element, or pointer dereference")
    def expr(self,e,env):
        self.line = e.line
        if e.op == "string": return AgType("Array", AgType("char"), len(e.value))
        if e.op == "convert": return e.value
        if e.op == "cast":
            target = e.value
            actual = self.converted(e.children[0], env)
            if target.name == "void": return target
            if target.name != "Pointer": self.type_exists(target)
            if target.name == "Pointer":
                target = e.value = self.resolve(target, env)
                self.same(target, actual, e.line)
            elif not (target.name in NUMERIC and actual.name in NUMERIC or
                      target.name == "bool" and actual.name in ("Pointer", "Null")):
                raise AgError(f"invalid cast from {actual} to {target}")
            return target
        if e.op == "sizeof":
            ty = self.resolve(e.value, env) if e.value else self.expr(e.children[0], env)
            e.op, e.value, e.children = "literal", self.sizeof(ty), None
            return AgType("int")
        if e.op == "decay": return AgType("Pointer", self.expr(e.children[0], env).element)
        if e.op == "null": return AgType("Null")
        if e.op == "address": return AgType("Pointer", self.lvalue(e.children[0], env, e.line, address=True))
        if e.op == "deref":
            ty = self.converted(e.children[0], env)
            if ty.name != "Pointer": raise AgError(f"line {e.line}: dereference requires a typed pointer")
            return ty.element
        if e.op == "alloc":
            self.type_exists(e.value)
            return AgType("Pointer", e.value)
        if e.op == "free":
            ty = self.expr(e.children[0], env)
            if ty.name not in ("Pointer", "Null"): raise AgError(f"line {e.line}: free requires a pointer")
            if ty.name == "Pointer" and ty.element.const:
                raise AgError(f"line {e.line}: free cannot discard const")
            return AgType("void")
        if e.op=="literal":
            if e.precision: return AgType(e.precision)
            return AgType("bool") if isinstance(e.value,bool) else AgType("int")
        if e.op=="name":
            for scope in reversed(env):
                if e.value in scope: return scope[e.value]
            raise AgError(f"line {e.line}: unknown variable {e.value}")
        if e.op=="struct_init":
            if e.value not in self.structs: raise AgError(f"line {e.line}: designated initializer needs a known structure type")
            expected = self.structs[e.value]; given = {}
            for n, x in e.children:
                if n in given or n not in expected: raise AgError(f"line {e.line}: duplicate or unknown field {n}")
                given[n] = self.expr_expected(x, expected[n], env)
            for n, t in given.items(): self.same(expected[n], t, e.line)
            return AgType(e.value)
        if e.op=="compound_literal":
            if e.children[0].op not in ("array_init", "char_init") and not (e.children[0].op == "struct_init" and e.children[0].value):
                e.value = self.initialize(e.value, e.children[0], env)
            return e.value
        if e.op == "list": raise AgError("array initializer needs a declared type")
        if e.op=="field":
            t=self.expr(e.children[0],env)
            if t.name not in self.structs or e.value not in self.structs[t.name]: raise AgError(f"line {e.line}: unknown field {e.value} on {t}")
            return t.member(self.structs[t.name][e.value])
        if e.op in ("index", "pointer_index"):
            t=self.expr(e.children[0],env); self.integer_expr(e.children[1], env)
            if t.name == "Pointer": e.op = "pointer_index"
            elif t.name == "Array": e.value = t.length
            else: raise AgError(f"line {e.line}: indexing requires an array or pointer")
            return t.element
        if e.op=="call":
            if e.value.op!="name": raise AgError(f"line {e.line}: invalid function call")
            n=e.value.value
            if n not in self.visible_funcs: raise AgError(f"line {e.line}: function {n} must be declared before use")
            function = self.funcs[n]
            rt,params=function.returns,function.params
            if len(e.children)!=len(params): raise AgError(f"line {e.line}: wrong argument count for {n}")
            for argument,(expected,_) in zip(e.children,params):
                self.same(expected,self.expr_expected(argument,expected,env),e.line)
            e.function_id = function.id
            return rt
        if e.op in ("assign", "prefix", "postfix"):
            target = self.lvalue(e.children[0], env, e.line)
            if target.name == "Array": raise AgError("arrays cannot be assigned")
            if not writable(target, self.structs): raise AgError(f"line {e.line}: cannot assign immutable {target}")
            if e.value == "=":
                self.same(target, self.expr_expected(e.children[1], target, env), e.line)
            else:
                if target.name == "Pointer":
                    if e.value not in ("++", "--", "+=", "-="): raise AgError("invalid pointer update")
                    if e.op == "assign": self.integer_expr(e.children[1], env)
                else:
                    if target.name not in NUMERIC or target.name == "bool": raise AgError("invalid update target")
                    if e.op == "assign":
                        rhs = e.children[1]; actual = self.expr(rhs, env)
                        if actual.name not in NUMERIC: raise AgError("expected numeric operand")
                        if e.value not in ("+=", "-=", "*=", "/=") and (target.name in REAL or actual.name in REAL):
                            raise AgError("expected integer operands")
                        if target.name in REAL or actual.name in REAL:
                            e.precision = "double" if "double" in (target.name, actual.name) else "float"
                        if actual.name in ("bool", "char"): self.coerce(rhs, actual, AgType.int())
                    e.numeric_target = target.name
            return target
        if e.op == "comma":
            self.expr(e.children[0], env)
            return self.converted(e.children[1], env)
        if e.op == "conditional":
            cond, yes, no = e.children
            self.condition(cond, env)
            a, b = self.converted(yes, env), self.converted(no, env)
            if a.name in NUMERIC and b.name in NUMERIC: return self.common_numeric(yes, no, a, b)
            if a.name == "Null": a, b = b, a
            if a.name == b.name == "Pointer" and b.element.accepts_target(a.element): a, b = b, a
            self.same(a, b, e.line)
            return a
        if e.op=="unary":
            child = e.children[0]
            if e.value == "!": return self.condition(child, env)
            ty = self.expr(child, env)
            if ty.name in REAL and e.value != "~": return ty
            if ty.name not in INTEGRAL: raise AgError("invalid unary operand")
            return self.coerce(child, ty, AgType.int())
        if e.op=="binary":
            op = e.value
            left, right = e.children
            if op in ("&&", "||"):
                self.condition(left, env); self.condition(right, env); return AgType.bool()
            a, b = (self.converted(child, env) for child in e.children)
            if a.name in NUMERIC and b.name in NUMERIC:
                ty = self.common_numeric(left, right, a, b)
                if op in ("==", "!=", "<", "<=", ">", ">="): return AgType.bool()
                if ty.name in REAL:
                    if op not in ("+", "-", "*", "/"): raise AgError("expected integer operands")
                    e.precision = ty.name
                return ty
            if a.name in INTEGRAL: a = self.coerce(left, a, AgType.int())
            if b.name in INTEGRAL: b = self.coerce(right, b, AgType.int())
            if op in ("+", "-") and a.name == "Pointer" and b.name == "int": return a
            if op == "+" and a.name == "int" and b.name == "Pointer": return b
            if a.name == b.name == "Pointer" and b.element.accepts_target(a.element): a, b = b, a
            if op in ("-", "<", "<=", ">", ">=") and a.name == b.name == "Pointer":
                self.same(a, b, e.line)
                return AgType("int" if op == "-" else "bool")
            if op in ("==","!="):
                if a.name == "Null": a, b = b, a
                self.same(a,b,e.line)
                if not self.comparable(a): raise AgError(f"line {e.line}: {a} does not support equality")
                return AgType("bool")
            raise AgError(f"line {e.line}: invalid operands {a} {op} {b}")
        raise AgError(f"line {e.line}: unsupported expression {e.op}")
    def comparable(self,ty):
        if ty.name in NUMERIC or ty.name in ("Pointer","Null"): return True
        return ty.name in self.structs and all(self.comparable(t) for t in self.structs[ty.name].values())


class AgProgram:
    """Checked AgLang source with reusable Python-callable functions."""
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
        """Bind a source function, optionally requiring an exact signature."""
        function = self._resolve(name, params, returns)
        checker = Checker(self._structs, self._funcs)
        for ty, _ in function.params: checker.boundary_type(ty)
        checker.boundary_type(function.returns, allow_void=True)

        def invoke(*args):
            with self.create_vm() as vm:
                return vm._invoke(function, args)

        invoke.__name__ = name
        return invoke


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
    def __init__(self, program, *, memory_limit=8_000_000):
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
        if count > self._memory.limit - self._memory.used: raise AgError("VM memory limit exceeded")
        ctx.allocate(count)
        if values is None:
            data = [ctx.zero_value(ty) for _ in range(count)]
        else:
            data = [ctx.language_value(ty, v, f"array[{i}]") for i, v in enumerate(values)]
        cell = self._memory.create(data, "python",
                                   sum(ctx.size(v) for v in data))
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
        ctx = self._active = Interpreter(self)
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
    """Execute an AgLang program through its parameterless int main entry point."""
    program = compile(source, modules=modules, libraries=libraries)
    if "main" not in program._funcs:
        raise AgError("program must define int main(); use compile().function() for embedding")
    return program.function("main")()


def main():
    parser=argparse.ArgumentParser(description="Run an AgLang .ag source file")
    parser.add_argument("file", help="AgLang source file (.ag)")
    args=parser.parse_args()
    if not args.file.endswith(".ag"):
        parser.error("source files must use the .ag extension")
    try:
        with open(args.file,"r",encoding="utf-8") as f: source=f.read()
        result=run(source)
        print(json.dumps(result, ensure_ascii=True))
        return 0
    except (AgError, OSError, UnicodeError) as exc:
        print(f"AgLang error: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__": raise SystemExit(main())
