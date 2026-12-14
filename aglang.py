"""Small reference interpreter for AgLang v0.1."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Callable, Mapping


@dataclass(frozen=True)
class HostFunction:
    """A typed function implemented by the embedding host."""
    params: tuple[Type, ...]
    returns: Type
    implementation: Callable[..., object]


@dataclass(frozen=True)
class HostModule:
    """Types and functions explicitly made available to AgLang programs."""
    structs: Mapping[str, Mapping[str, Type]]
    functions: Mapping[str, HostFunction]


class AgError(Exception):
    pass


@dataclass
class Token:
    kind: str
    value: str
    line: int
    col: int


def lex(source: str) -> list[Token]:
    if source.startswith("\ufeff"):
        source = source[1:]
    tokens: list[Token] = []
    i = 0
    line = col = 1
    two = {"==", "!=", "<=", ">=", "&&", "||", "++", "--",
           "+=", "-=", "*=", "/=", "%=", "->"}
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
        if c == '"':
            # 处理字符串
            i += 1; col += 1; chars = []
            while i < len(source) and source[i] != '"':
                ch = source[i]
                if ch in "\r\n": raise AgError(f"{ln}:{cl}: line break in string")  # 字符串行内未闭合
                if ch == "\\":
                    # 处理转义
                    i += 1; col += 1
                    if i == len(source): break
                    esc = source[i]
                    table = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}
                    if esc not in table: raise AgError(f"{line}:{col}: invalid escape \\{esc}")
                    chars.append(table[esc])
                else: chars.append(ch)
                i += 1; col += 1
            if i == len(source): raise AgError(f"{ln}:{cl}: unterminated string")
            i += 1; col += 1
            tokens.append(Token("str", "".join(chars), ln, cl)); continue
        if c.isascii() and (c.isalpha() or c == "_"):
            # 处理标识符和关键字
            j = i
            while i < len(source) and source[i].isascii() and (source[i].isalnum() or source[i] == "_"): i += 1; col += 1
            word = source[j:i]
            tokens.append(Token(word if word in {
                "import", "struct", "const", "if", "else",
                "while", "for", "break", "continue", "return", "true", "false", "NULL", "alloc", "free",
            } else "id", word, ln, cl)); continue
        if c in "0123456789":
            # 处理整数
            j = i
            while i < len(source) and source[i] in "0123456789": i += 1; col += 1
            tokens.append(Token("int", source[j:i], ln, cl)); continue
        op = source[i:i+2]
        # 处理长度为二的运算符
        if op in two: tokens.append(Token(op, op, ln, cl)); i += 2; col += 2; continue
        # 处理长度为一的符号
        if c in "{}()[];,:.+-*/%!<>& =":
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


@dataclass
class Stmt:
    op: str
    value: object = None
    children: list[object] | None = None
    line: int = 1


@dataclass(frozen=True)
class Type:
    name: str
    element: Type | None = None

    def __str__(self):
        if self.name == "List": return f"{self.element}[]"
        if self.name == "Pointer": return f"{self.element}*"
        return self.name


@dataclass(frozen=True)
class Function:
    id: int
    name: str
    returns: Type
    params: tuple[tuple[Type, str], ...]
    body: Stmt | None = None
    implementation: Callable[..., object] | None = None
    builtin: bool = False


class Parser:
    def __init__(self, source: str, modules=None):
        self.ts = lex(source); self.i = 0; self.known_types = {"int", "bool", "str", "void"}
        self.modules = modules or {}; self.imported_modules = set()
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
        if t.value in {"int", "bool", "str", "void", "List", "Pointer", "Null", "str_len", "array_len"}:
            raise AgError(f"{t.line}:{t.col}: reserved name {t.value}")
        return t.value
    def is_type_start(self):
        return self.t.kind == "id" and self.t.value in self.known_types
    def array_suffix(self, typ):
        while self.accept("["):
            if self.t.kind != "]":
                raise AgError(f"{self.t.line}:{self.t.col}: fixed-size arrays are not supported; use []")
            self.take("]")
            typ = Type("List", typ)
        return typ
    def typ(self):
        token = self.take("id"); n = token.value
        if n not in self.known_types: raise AgError(f"{token.line}:{token.col}: type {n} must be declared before use")
        ty = Type(n)
        while self.t.kind in ("*", "["):
            if self.accept("*"): ty = Type("Pointer", ty)
            else: ty = self.array_suffix(ty)
        return ty
    def program(self):
        structs = {}
        funcs = {
            "str_len": Function(0, "str_len", Type("int"), ((Type("str"), "value"),),
                                implementation=lambda value: len(value.encode("utf-8")), builtin=True),
            "array_len": Function(1, "array_len", Type("int"), ((Type("List"), "value"),),
                                 implementation=len, builtin=True),
        }
        while self.t.kind != "eof":
            if self.accept("import"):
                module = self.take("id").value; self.take(";")
                if module not in self.modules: raise AgError(f"unknown host module {module}")
                if module in self.imported_modules: raise AgError(f"duplicate import {module}")
                self.imported_modules.add(module)
                for name, fields in self.modules[module].structs.items():
                    self.export_name(name)
                    if name in structs or name in funcs: raise AgError(f"duplicate declaration {name}")
                    for field, ty in fields.items():
                        self.export_name(field)
                        element = ty
                        while isinstance(element, Type) and element.name == "List":
                            element = element.element
                        if isinstance(element, Type) and element.name == "Pointer":
                            raise AgError(f"type {element} cannot cross the Python boundary")
                        if not isinstance(element, Type) or element.name not in self.known_types - {"void"}:
                            raise AgError(f"host structure {name} field {field} uses an undeclared type")
                    structs[name] = dict(fields); self.known_types.add(name)
                for name, function in self.modules[module].functions.items():
                    self.export_name(name)
                    if name in funcs or name in structs or name in ("str_len", "array_len"): raise AgError(f"duplicate declaration {name}")
                    params = tuple((ty, f"arg{i}") for i, ty in enumerate(function.params))
                    funcs[name] = Function(len(funcs), name, function.returns, params,
                                           implementation=function.implementation)
                continue
            if self.accept("struct"):
                n = self.name(); self.take("{"); fields = {}
                if n in structs or n in funcs: raise AgError(f"duplicate declaration {n}")
                self.known_types.add(n)
                while self.t.kind != "}":
                    ty = self.typ(); fn = self.name(); ty = self.array_suffix(ty); self.take(";")
                    element = ty
                    while element.name == "List": element = element.element
                    if element.name == n: raise AgError(f"recursive value field {n}.{fn} requires a pointer")
                    if fn in fields: raise AgError(f"duplicate field {fn}")
                    fields[fn] = ty
                self.take("}")
                structs[n] = fields
                self.accept(";")
            else:
                rt = self.typ(); n = self.name(); self.take("("); params = []
                if self.t.kind != ")":
                    while True:
                        ty = self.typ(); pn = self.name(); ty = self.array_suffix(ty); params.append((ty, pn))
                        if not self.accept(","): break
                self.take(")"); body = self.block()
                body.value = (set(funcs) | {n}, set(structs))
                if n in funcs or n in structs or n in ("str_len", "array_len"): raise AgError(f"duplicate declaration {n}")
                funcs[n] = Function(len(funcs), n, rt, tuple(params), body=body)
        if "main" in funcs and (funcs["main"].returns != Type("int") or funcs["main"].params):
            raise AgError("program must define int main()")
        return structs, funcs
    @staticmethod
    def export_name(name):
        if not name.isascii() or not name.isidentifier() or name in {
            "import", "struct", "const", "if", "else", "while", "for",
            "break", "continue", "return", "true", "false", "int", "bool", "str", "void",
            "List", "Pointer", "Null", "NULL", "alloc", "free", "str_len", "array_len", "main"
        }: raise AgError(f"invalid host export name {name}")
    def block(self):
        start = self.take("{"); out = []
        while self.t.kind != "}": out.append(self.statement())
        self.take("}"); return Stmt("block", children=out, line=start.line)
    def declaration(self):
        t = self.t
        mutable = True
        if self.accept("const"): mutable = False
        typ = self.typ(); name = self.name(); typ = self.array_suffix(typ)
        if not self.accept("="):
            raise AgError(f"{self.t.line}:{self.t.col}: declarations require an initializer")
        initializer = self.initializer() if self.t.kind == "{" else self.expr()
        return Stmt("decl", (name, typ, mutable), [initializer], t.line)
    def simple_statement(self, semicolon=True):
        if self.t.kind == "const" or self.is_type_start():
            result = self.declaration()
        elif self.t.kind in ("++", "--"):
            t = self.take(); target = self.expr(7)
            result = Stmt("update", (target, t.kind), line=t.line)
        else:
            t = self.t; e = self.expr()
            if self.t.kind in ("=", "+=", "-=", "*=", "/=", "%="):
                op = self.take().kind; rhs = self.expr()
                result = Stmt("assign", e, [rhs], t.line) if op == "=" else Stmt("compound", (e, op), [rhs], t.line)
            elif self.t.kind in ("++", "--"):
                op = self.take().kind
                result = Stmt("update", (e, op), line=t.line)
            elif e.op in ("call", "free", "alloc"):
                result = Stmt("expr", children=[e], line=t.line)
            else:
                raise AgError(f"{t.line}:{t.col}: expression is not a statement")
        if semicolon: self.take(";")
        return result
    def statement(self):
        t = self.t
        if self.accept("{"): self.i -= 1; return self.block()
        if self.t.kind == "const" or self.is_type_start():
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
            init = None if self.t.kind == ";" else self.simple_statement(False)
            self.take(";")
            cond = None if self.t.kind == ";" else self.expr()
            self.take(";")
            post = None if self.t.kind == ")" else self.simple_statement(False)
            self.take(")")
            return Stmt("for", children=[init, cond, post, self.statement()], line=t.line)
        if self.accept("break"):
            self.take(";"); return Stmt("break", line=t.line)
        if self.accept("continue"):
            self.take(";"); return Stmt("continue", line=t.line)
        if self.accept("return"):
            e = None if self.t.kind == ";" else self.expr(); self.take(";"); return Stmt("return", children=[e], line=t.line)
        return self.simple_statement()
    PRE = {"||":1,"&&":2,"==":3,"!=":3,"<":4,"<=":4,">":4,">=":4,"+":5,"-":5,"*":6,"/":6,"%":6}
    def initializer(self):
        start = self.take("{")
        if self.t.kind == ".":
            pairs = []
            while True:
                self.take("."); key = self.name(); self.take("=")
                value = self.initializer() if self.t.kind == "{" else self.expr()
                pairs.append((key, value))
                if not self.accept(",") or self.t.kind == "}": break
            self.take("}")
            return Expr("struct_init", children=pairs, line=start.line)
        items = []
        if self.t.kind != "}":
            while True:
                items.append(self.initializer() if self.t.kind == "{" else self.expr())
                if not self.accept(",") or self.t.kind == "}": break
        self.take("}")
        return Expr("list", children=items, line=start.line)
    def expr(self, minp=1):
        t = self.take()
        if t.kind == "-" and self.t.kind == "int" and self.t.value.lstrip("0") == "9223372036854775808":
            self.take(); e = Expr("literal", -9223372036854775808, line=t.line)
        elif t.kind in ("!", "-"): e = Expr("unary", t.kind, [self.expr(7)], t.line)
        elif t.kind in ("&", "*"):
            e = Expr("address" if t.kind == "&" else "deref", children=[self.expr(7)], line=t.line)
        elif t.kind == "NULL": e = Expr("null", line=t.line)
        elif t.kind in ("alloc", "free"):
            self.take("(")
            e = (Expr("alloc", self.typ(), line=t.line) if t.kind == "alloc"
                 else Expr("free", children=[self.expr()], line=t.line))
            self.take(")")
        elif t.kind == "(":
            if self.is_type_start():
                ty = self.typ(); self.take(")")
                e = Expr("compound_literal", ty, [self.initializer()], t.line)
            else:
                e = self.expr(); self.take(")")
        elif t.kind == "int":
            digits = t.value.lstrip("0") or "0"
            if len(digits)>19 or len(digits)==19 and digits>"9223372036854775807": raise AgError(f"{t.line}:{t.col}: integer literal out of range")
            e = Expr("literal", int(digits), line=t.line)
        elif t.kind == "str": e = Expr("literal", t.value, line=t.line)
        elif t.kind in ("true", "false"): e = Expr("literal", t.kind == "true", line=t.line)
        elif t.kind == "id":
            e = Expr("name", t.value, line=t.line)
        else: raise AgError(f"{t.line}:{t.col}: expected expression")
        while True:
            if self.t.kind == "(" and 8 >= minp:
                self.take(); args=[]
                if self.t.kind != ")":
                    while True:
                        args.append(self.expr())
                        if not self.accept(","): break
                self.take(")"); e = Expr("call", e, args, e.line); continue
            if self.accept("."):
                e = Expr("field", self.name(), [e], e.line); continue
            if self.accept("->"):
                e = Expr("field", self.name(), [Expr("deref", children=[e], line=e.line)], e.line); continue
            if self.accept("["):
                idx=self.expr(); self.take("]"); e=Expr("index", children=[e,idx], line=e.line); continue
            p = self.PRE.get(self.t.kind, 0)
            if p < minp: break
            op=self.take().kind; right=self.expr(p+1); e=Expr("binary", op, [e,right], e.line)
        return e


@dataclass(eq=False)
class Cell:
    value: object
    heap: bool = False
    alive: bool = True

    def release(self):
        self.alive = False
        self.value = None


@dataclass(frozen=True)
class Location:
    cell: Cell
    path: tuple[str | int, ...] = ()


class Interpreter:
    def __init__(self, structs, funcs):
        self.structs=structs; self.steps=0; self.depth=0; self.allocated=0
        self.functions = {function.id: function for function in funcs.values()}
        self.heap = set()
    def close(self):
        for cell in self.heap: cell.release()
        self.heap.clear()
    @staticmethod
    def leave_scope(env):
        for cell in env.pop().values(): cell.release()
    def zero_value(self, ty):
        if ty.name == "int": return 0
        if ty.name == "bool": return False
        if ty.name == "str": return ""
        if ty.name == "List": return []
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
    def call(self, function_id: int, args):
        if function_id not in self.functions: raise AgError(f"unbound function ID {function_id}")
        function = self.functions[function_id]
        name, rt, params, body = function.name, function.returns, function.params, function.body
        if len(args) != len(params): raise AgError(f"{name} expects {len(params)} arguments")
        if function.builtin:
            if function.implementation is None: raise AgError(f"function {name} has no implementation")
            return function.implementation(*args)
        for (ty, _), value in zip(params, args): self.check_value(ty, value)
        if function.implementation is not None:
            try:
                result = function.implementation(*(self.host_value(value) for value in args))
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
            raise AgError(f"{exc}\n  in {name}()") from None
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
            return self.eval_inner(e,env)
        except AgError as exc:
            if str(exc).startswith("line "): raise
            raise AgError(f"line {e.line}: {exc}") from None
    def eval_inner(self,e,env):
        self.tick(e.line)
        if e.op == "literal":
            if isinstance(e.value,str): self.allocate(len(e.value.encode("utf-8")))
            return e.value
        if e.op == "name":
            for scope in reversed(env):
                if e.value in scope: return scope[e.value].value
            raise AgError(f"line {e.line}: unknown variable {e.value}")
        if e.op == "null": return None
        if e.op == "address":
            location = self.location(e.children[0], env)
            self.load(location)
            return location
        if e.op == "deref": return self.load(self.location(e, env))
        if e.op == "alloc":
            self.allocate(1)
            cell = Cell(self.zero_value(e.value), heap=True)
            self.heap.add(cell)
            return Location(cell)
        if e.op == "free":
            pointer = self.eval(e.children[0], env)
            if pointer is None: return None
            if not pointer.cell.heap or pointer.path: raise AgError("free requires a heap base pointer")
            if not pointer.cell.alive: raise AgError("double free")
            self.heap.remove(pointer.cell)
            pointer.cell.release()
            return None
        if e.op == "list":
            self.allocate(len(e.children))
            return [self.eval(x,env) for x in e.children]
        if e.op == "compound_literal": return self.eval(e.children[0], env)
        if e.op == "struct_init":
            if e.value not in self.structs: raise AgError(f"unknown structure {e.value}")
            self.allocate(len(e.children))
            vals={k:self.eval(v,env) for k,v in e.children}
            fields=self.structs[e.value]
            if set(vals)!=set(fields): raise AgError(f"{e.value} literal must provide fields {', '.join(fields)}")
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
            if not isinstance(vals,list) or idx<0 or idx>=len(vals): raise AgError("array index out of range")
            return vals[idx]
        if e.op == "call":
            if e.function_id is None: raise AgError("unbound function call")
            return self.call(e.function_id,[self.eval(x,env) for x in e.children])
        if e.op == "unary":
            v=self.eval(e.children[0],env)
            if e.value == "!":
                if not isinstance(v,bool): raise AgError("! expects bool")
                return not v
            if not isinstance(v,int) or isinstance(v,bool): raise AgError("unary - expects int")
            return self.checked(-v)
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
            if op=="+" and isinstance(a,str) and isinstance(b,str):
                self.allocate(len(a.encode("utf-8"))+len(b.encode("utf-8")))
                return a+b
            if not isinstance(a,int) or isinstance(a,bool) or not isinstance(b,int) or isinstance(b,bool): raise AgError(f"{op} expects int operands")
            if op=="+": return self.checked(a+b)
            if op=="-": return self.checked(a-b)
            if op=="*": return self.checked(a*b)
            if op in ("/","%"):
                if b==0: raise AgError("division by zero")
                if a == -9223372036854775808 and b == -1: raise AgError("integer overflow")
                q=abs(a)//abs(b) * (-1 if (a<0) != (b<0) else 1)
                return q if op=="/" else a-q*b
            return {"<":lambda:a<b,"<=":lambda:a<=b,">":lambda:a>b,">=":lambda:a>=b}[op]()
        raise AgError(f"unsupported expression {e.op}")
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
        if e.op == "name":
            for scope in reversed(env):
                if e.value in scope: return Location(scope[e.value])
            raise AgError(f"unknown variable {e.value}")
        if e.op == "deref":
            pointer = self.eval(e.children[0], env)
            if pointer is None: raise AgError(f"line {e.line}: null pointer dereference")
            return pointer
        if e.op in ("field", "index"):
            base = self.location(e.children[0], env)
            key = e.value if e.op == "field" else self.eval(e.children[1], env)
            return Location(base.cell, (*base.path, key))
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
        _, parents = self.walk_location(location)
        # Rebuild the path instead of mutating aggregates shared by value copies.
        for parent, key in reversed(parents):
            if isinstance(key, int):
                self.allocate(len(parent))
                items = parent.copy(); items[key] = value; value = items
            else:
                self.allocate(len(parent[1]))
                fields = parent[1].copy(); fields[key] = value; value = (parent[0], fields)
        location.cell.value = value
    def update_lvalue(self, target, op, env):
        location = self.location(target, env)
        value = self.load(location)
        if not isinstance(value, int) or isinstance(value, bool): raise AgError(f"{op} expects int lvalue")
        self.store(location, self.checked(value + (1 if op == "++" else -1)))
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
        elif s.op=="decl":
            name,ty,mutable=s.value; v=self.eval(s.children[0],env)
            self.check_value(ty,v)
            if any(name in scope for scope in env): raise AgError(f"duplicate or shadowed name {name}")
            env[-1][name]=Cell(v)
        elif s.op=="assign":
            value = self.eval(s.children[0], env)
            self.store(self.location(s.value, env), value)
        elif s.op=="compound":
            target, op = s.value
            location = self.location(target, env)
            left = self.load(location); right = self.eval(s.children[0], env)
            if not isinstance(left, int) or isinstance(left, bool) or not isinstance(right, int) or isinstance(right, bool):
                raise AgError(f"{op} expects int operands")
            arithmetic = {"+=":"+", "-=":"-", "*=":"*", "/=":"/", "%=":"%"}[op]
            result = self.eval_inner(Expr("binary", arithmetic, [Expr("literal", left), Expr("literal", right)], s.line), env)
            self.store(location, result)
        elif s.op=="update":
            target, op = s.value; self.update_lvalue(target, op, env)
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
        valid = {"int":lambda:isinstance(v,int) and not isinstance(v,bool),"bool":lambda:isinstance(v,bool),"str":lambda:isinstance(v,str)}
        if ty.name in valid and not valid[ty.name](): raise AgError(f"expected {ty}")
        if ty.name == "int": self.checked(v)
        if ty.name == "void" and v is not None: raise AgError("expected void")
        if ty.name == "Pointer" and v is not None and not isinstance(v, Location): raise AgError(f"expected {ty}")
        if ty.name=="List":
            if not isinstance(v,list): raise AgError(f"expected {ty}")
            for x in v:
                self.tick(1)
                self.check_value(ty.element,x)
        if ty.name in self.structs:
            if not (isinstance(v,tuple) and len(v)==2 and v[0]==ty.name and isinstance(v[1],dict)):
                raise AgError(f"expected {ty}")
            if set(v[1]) != set(self.structs[ty.name]): raise AgError(f"invalid fields for {ty}")
            for field, field_type in self.structs[ty.name].items():
                self.tick(1); self.check_value(field_type,v[1][field])
    def host_value(self, value):
        self.tick(1)
        if isinstance(value, Location): raise AgError("pointers cannot cross the Python boundary")
        if isinstance(value, tuple):
            self.allocate(len(value[1]))
            return {key: self.host_value(item) for key, item in value[1].items()}
        if isinstance(value, list):
            self.allocate(len(value))
            return [self.host_value(item) for item in value]
        return value
    def language_value(self, ty, value, path):
        self.tick(1)
        if ty.name in self.structs:
            fields = self.structs[ty.name]
            if type(value) is not dict:
                raise AgError(f"{path}: expected {ty} dictionary")
            if len(value) != len(fields) or any(type(key) is not str or key not in fields for key in value):
                raise AgError(f"{path}: invalid fields for {ty}")
            self.allocate(len(fields))
            return (ty.name, {key: self.language_value(field, value[key], f"{path}.{key}")
                              for key, field in fields.items()})
        if ty.name == "List" and type(value) is list:
            self.allocate(len(value))
            return [self.language_value(ty.element, item, f"{path}[{i}]") for i, item in enumerate(value)]
        expected = {"int": int, "bool": bool, "str": str, "void": type(None)}
        if type(value) is expected.get(ty.name):
            if ty.name == "str":
                if len(value) > 1_000_000: raise AgError(f"{path}: string size limit exceeded")
                try: self.allocate(len(value.encode("utf-8")))
                except UnicodeError: raise AgError(f"{path}: expected valid UTF-8 text") from None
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
        self.structs, self.funcs = structs, funcs; self.line = 1; self.loop_depth = 0
    def check(self):
        for name, fields in self.structs.items():
            for ty in fields.values(): self.type_exists(ty)
        for name, function in self.funcs.items():
            if function.builtin: continue
            rt, params, body = function.returns, function.params, function.body
            if body is None:
                if not callable(function.implementation): raise AgError(f"host function {name} must be callable")
                self.boundary_type(rt, allow_void=True)
                for ty, _ in params: self.boundary_type(ty)
                continue
            self.line = body.line
            self.visible_funcs, self.visible_structs = body.value
            self.type_exists(rt, allow_void=True)
            env=[{pn:(ty,False) for ty,pn in params}]
            if len(env[0]) != len(params): raise AgError(f"duplicate parameter in {name}")
            for ty,pn in params:
                self.type_exists(ty)
                if pn in self.funcs or pn in self.structs or pn in ("str_len","array_len"):
                    raise AgError(f"parameter {pn} hides a global name")
            self.stmt(body,env,rt)
            if rt.name != "void" and not self.returns(body): raise AgError(f"function {name} may not return {rt}")
    def type_exists(self, ty, allow_void=False):
        if not isinstance(ty, Type): raise AgError("expected a Type declaration")
        if ty.name == "void" and allow_void: return
        if ty.name not in ("int","bool","str", "List", "Pointer") and ty.name not in self.structs: raise AgError(f"unknown type {ty}")
        if ty.name in ("List", "Pointer"):
            if ty.element is None: raise AgError(f"invalid compound type {ty}")
            self.type_exists(ty.element)
        elif ty.element is not None:
            raise AgError(f"unexpected element type on {ty}")
    def boundary_type(self, ty, allow_void=False):
        self.type_exists(ty, allow_void)
        seen = set()

        def visit(value_type):
            if value_type.name == "List":
                visit(value_type.element)
            elif value_type.name in self.structs and value_type.name not in seen:
                seen.add(value_type.name)
                for field in self.structs[value_type.name].values(): visit(field)
            elif value_type.name not in self.structs and value_type.name not in ("int", "bool", "str", "void"):
                raise AgError(f"type {value_type} cannot cross the Python boundary")

        visit(ty)
    def returns(self,s):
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
        elif s.op=="decl":
            n,t,_=s.value; self.type_exists(t)
            actual = self.expr_expected(s.children[0], t, env)
            self.same(t,actual,s.line)
            if any(n in scope for scope in env) or n in self.funcs or n in self.structs or n in ("str_len","array_len"): raise AgError(f"line {s.line}: duplicate or shadowed name {n}")
            env[-1][n]=(t,s.value[2])
        elif s.op=="assign":
            target = s.value; target_type = self.lvalue(target, env, s.line)
            self.same(target_type, self.expr_expected(s.children[0], target_type, env), s.line)
        elif s.op=="compound":
            target, op = s.value; target_type = self.lvalue(target, env, s.line)
            self.same(Type("int"), target_type, s.line); self.same(Type("int"), self.expr(s.children[0], env), s.line)
        elif s.op=="update":
            target, _ = s.value; self.same(Type("int"), self.lvalue(target, env, s.line), s.line)
        elif s.op=="expr": self.expr(s.children[0],env)
        elif s.op=="return":
            result = s.children[0]
            actual=Type("void") if result is None else self.expr_expected(result, rt, env)
            if rt.name == "void" and result is not None: raise AgError(f"line {s.line}: void return must not have a value")
            if result is not None and result.op == "address":
                target = result.children[0]
                while target.op == "field": target = target.children[0]
                if target.op == "name": raise AgError(f"line {s.line}: cannot return address of local {target.value}")
            self.same(rt,actual,s.line)
        elif s.op=="if":
            self.same(Type("bool"), self.expr(s.children[0], env), s.line)
            self.scoped_stmt(s.children[1], env, rt)
            if s.children[2] is not None: self.scoped_stmt(s.children[2], env, rt)
        elif s.op=="while":
            self.same(Type("bool"), self.expr(s.children[0], env), s.line)
            self.loop_depth += 1
            self.scoped_stmt(s.children[1], env, rt)
            self.loop_depth -= 1
        elif s.op=="for":
            env.append({})
            init, cond, post, body = s.children
            if init is not None: self.stmt(init, env, rt)
            if cond is not None: self.same(Type("bool"), self.expr(cond, env), s.line)
            self.loop_depth += 1
            self.scoped_stmt(body, env, rt)
            self.loop_depth -= 1
            if post is not None: self.stmt(post, env, rt)
            env.pop()
        elif s.op in ("break", "continue"):
            if self.loop_depth == 0: raise AgError(f"line {s.line}: {s.op} outside loop")
    def same(self,a,b,line):
        if a.name == "Pointer" and b.name == "Null": return
        if a!=b: raise AgError(f"line {line}: expected {a}, got {b}")
    def expr_expected(self, e, expected, env):
        if e.op == "compound_literal":
            self.type_exists(e.value)
            self.same(e.value, self.expr_expected(e.children[0], e.value, env), e.line)
            return e.value
        if e.op == "list" and not e.children and expected.name in self.structs:
            e.op = "struct_init"
        if e.op == "struct_init":
            if expected.name not in self.structs:
                raise AgError(f"line {e.line}: designated initializer requires a structure type")
            e.value = expected.name
        if e.op == "list" and expected.name == "List":
            for item in e.children:
                self.same(expected.element, self.expr_expected(item, expected.element, env), e.line)
            return expected
        return self.expr(e, env)
    def lvalue(self, e, env, line, *, address=False):
        if e.op == "name":
            for scope in reversed(env):
                if e.value in scope:
                    if not scope[e.value][1]:
                        action = "take address of" if address else "assign"
                        raise AgError(f"line {line}: cannot {action} immutable variable {e.value}")
                    return scope[e.value][0]
            raise AgError(f"line {line}: unknown variable {e.value}")
        if e.op == "field":
            base = self.lvalue(e.children[0], env, line, address=address)
            if base.name not in self.structs or e.value not in self.structs[base.name]:
                raise AgError(f"line {line}: unknown field {e.value} on {base}")
            return self.structs[base.name][e.value]
        if e.op == "index":
            if address: raise AgError(f"line {line}: array elements are not addressable")
            base = self.lvalue(e.children[0], env, line)
            self.same(Type("int"), self.expr(e.children[1], env), line)
            if base.name != "List": raise AgError(f"line {line}: indexing requires an array")
            return base.element
        if e.op == "deref": return self.expr(e, env)
        raise AgError(f"line {line}: target must be a variable, field, array element, or pointer dereference")
    def expr(self,e,env):
        self.line = e.line
        if e.op == "null": return Type("Null")
        if e.op == "address": return Type("Pointer", self.lvalue(e.children[0], env, e.line, address=True))
        if e.op == "deref":
            ty = self.expr(e.children[0], env)
            if ty.name != "Pointer": raise AgError(f"line {e.line}: dereference requires a typed pointer")
            return ty.element
        if e.op == "alloc":
            self.type_exists(e.value)
            return Type("Pointer", e.value)
        if e.op == "free":
            ty = self.expr(e.children[0], env)
            if ty.name not in ("Pointer", "Null"): raise AgError(f"line {e.line}: free requires a pointer")
            return Type("void")
        if e.op=="literal":
            return Type("bool") if isinstance(e.value,bool) else Type("int") if isinstance(e.value,int) else Type("str")
        if e.op=="name":
            for scope in reversed(env):
                if e.value in scope: return scope[e.value][0]
            raise AgError(f"line {e.line}: unknown variable {e.value}")
        if e.op=="struct_init":
            if e.value not in self.visible_structs: raise AgError(f"line {e.line}: designated initializer needs a known structure type")
            expected = self.structs[e.value]; given = {}
            for n, x in e.children:
                if n in given or n not in expected: raise AgError(f"line {e.line}: duplicate or unknown field {n}")
                given[n] = self.expr_expected(x, expected[n], env)
            if set(given) != set(expected): raise AgError(f"line {e.line}: incomplete {e.value} initializer")
            for n, t in expected.items(): self.same(t, given[n], e.line)
            return Type(e.value)
        if e.op=="compound_literal":
            self.type_exists(e.value)
            return self.expr_expected(e.children[0], e.value, env)
        if e.op=="list":
            if not e.children:
                raise AgError(f"line {e.line}: empty arrays require a declared array type")
            elem=self.expr(e.children[0],env)
            if elem.name == "void": raise AgError(f"line {e.line}: unsupported array element type {elem}")
            for x in e.children[1:]: self.same(elem,self.expr(x,env),e.line)
            return Type("List",elem)
        if e.op=="field":
            t=self.expr(e.children[0],env)
            if t.name not in self.structs or e.value not in self.structs[t.name]: raise AgError(f"line {e.line}: unknown field {e.value} on {t}")
            return self.structs[t.name][e.value]
        if e.op=="index":
            t=self.expr(e.children[0],env); self.same(Type("int"),self.expr(e.children[1],env),e.line)
            if t.name!="List": raise AgError(f"line {e.line}: indexing requires an array")
            return t.element
        if e.op=="call":
            if e.value.op!="name": raise AgError(f"line {e.line}: invalid function call")
            n=e.value.value
            if n in ("str_len","array_len"):
                args=[self.expr(x,env) for x in e.children]
                ok=len(args)==1 and (args[0].name==("str" if n=="str_len" else "List"))
                if not ok: raise AgError(f"line {e.line}: invalid arguments to {n}")
                e.function_id = self.funcs[n].id
                return Type("int")
            if n not in self.visible_funcs: raise AgError(f"line {e.line}: function {n} must be declared before use")
            function = self.funcs[n]
            rt,params=function.returns,function.params
            if len(e.children)!=len(params): raise AgError(f"line {e.line}: wrong argument count for {n}")
            for argument,(expected,_) in zip(e.children,params):
                self.same(expected,self.expr_expected(argument,expected,env),e.line)
            e.function_id = function.id
            return rt
        if e.op=="unary":
            t=self.expr(e.children[0],env); want=Type("bool") if e.value=="!" else Type("int"); self.same(want,t,e.line); return want
        if e.op=="binary":
            op=e.value; a=self.expr(e.children[0],env); b=self.expr(e.children[1],env)
            if op in ("&&","||"): self.same(Type("bool"),a,e.line); self.same(a,b,e.line); return Type("bool")
            if op in ("==","!="):
                if a.name == "Null": a, b = b, a
                self.same(a,b,e.line)
                if not self.comparable(a): raise AgError(f"line {e.line}: {a} does not support equality")
                return Type("bool")
            if op=="+" and a.name==b.name=="str": return Type("str")
            self.same(Type("int"),a,e.line); self.same(a,b,e.line)
            return Type("bool") if op in ("<","<=",">",">=") else Type("int")
        raise AgError(f"line {e.line}: unsupported expression {e.op}")
    def comparable(self,ty):
        if ty.name in ("int","bool","str","Pointer","Null"): return True
        return ty.name in self.structs and all(self.comparable(t) for t in self.structs[ty.name].values())


class Program:
    """Checked AgLang source with reusable Python-callable functions."""
    def __init__(self, structs, funcs):
        self._structs, self._funcs = structs, funcs

    def function(self, name: str, *, params: tuple[Type, ...] | None = None,
                 returns: Type | None = None) -> Callable[..., object]:
        """Bind a source function, optionally requiring an exact signature."""
        function = self._funcs.get(name)
        if function is None or function.body is None:
            raise AgError(f"no AgLang source function {name}")
        types = tuple(ty for ty, _ in function.params)
        if (params is not None and params != types) or (returns is not None and returns != function.returns):
            raise AgError(f"signature mismatch for {name}: expected source signature "
                          f"{function.returns} {name}({', '.join(map(str, types))})")
        checker = Checker(self._structs, self._funcs)
        for ty in types: checker.boundary_type(ty)
        checker.boundary_type(function.returns, allow_void=True)

        def invoke(*args):
            interpreter = Interpreter(self._structs, self._funcs)
            try:
                if len(args) != len(types): raise AgError(f"{name} expects {len(types)} arguments")
                values = [interpreter.language_value(ty, value, f"{name} argument {param}")
                          for (ty, param), value in zip(function.params, args)]
                return interpreter.host_value(interpreter.call(function.id, values))
            except AgError as exc:
                raise AgError(f"runtime error: {exc}") from None
            except RecursionError:
                raise AgError("runtime resource error: source or value nesting is too deep") from None
            finally:
                interpreter.close()

        invoke.__name__ = name
        return invoke


def compile(source: str, *, modules: Mapping[str, HostModule] | None = None) -> Program:
    """Parse and check source once, without requiring a main function."""
    phase = "lexical"
    parser = checker = None
    try:
        if len(source) > 1_000_000: raise AgError("line 1: source exceeds 1,000,000 characters")
        parser = Parser(source, modules)
        phase = "syntax"
        structs, funcs = parser.program()
        phase = "static semantic"
        checker = Checker(structs, funcs)
        checker.check()
        return Program(structs, funcs)
    except AgError as exc:
        line = checker.line if checker else parser.t.line if parser else 1
        raise AgError(f"{phase} error (near line {line}): {exc}") from None
    except RecursionError:
        raise AgError(f"{phase} resource error: source or value nesting is too deep") from None


def run(source: str, *, modules: Mapping[str, HostModule] | None = None) -> int:
    """Execute an AgLang program through its parameterless int main entry point."""
    program = compile(source, modules=modules)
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
