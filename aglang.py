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


@dataclass(frozen=True)
class HostStruct:
    name: str
    fields: dict[str, object]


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
    two = {"==", "!=", "<=", ">=", "&&", "||"}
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
            tokens.append(Token(word if word in {"import", "struct", "let", "var", "if", "else", "while", "return", "true", "false"} else "id", word, ln, cl)); continue
        if c in "0123456789":
            # 处理整数
            j = i
            while i < len(source) and source[i] in "0123456789": i += 1; col += 1
            tokens.append(Token("int", source[j:i], ln, cl)); continue
        op = source[i:i+2]
        # 处理长度为二的运算符
        if op in two: tokens.append(Token(op, op, ln, cl)); i += 2; col += 2; continue
        # 处理长度为一的符号
        if c in "{}()[];,:.+-*/%!<> =":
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


@dataclass
class Type:
    name: str
    element: Type | None = None

    def __str__(self): return f"List<{self.element}>" if self.name == "List" else self.name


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
        if t.value in {"int", "bool", "str", "void", "List", "str_len", "list_len"}:
            raise AgError(f"{t.line}:{t.col}: reserved name {t.value}")
        return t.value
    def typ(self):
        token = self.take("id"); n = token.value
        if n == "List":
            self.take("<"); e = Type(self.take("id").value); self.take(">")
            if e.name in ("List", "void") or e.name not in self.known_types: raise AgError(f"{self.t.line}:{self.t.col}: unsupported list element type")
            return Type("List", e)
        if n not in self.known_types: raise AgError(f"{token.line}:{token.col}: type {n} must be declared before use")
        return Type(n)
    def program(self):
        structs = {}
        funcs = {
            "str_len": Function(0, "str_len", Type("int"), ((Type("str"), "value"),),
                                implementation=lambda value: len(value.encode("utf-8")), builtin=True),
            "list_len": Function(1, "list_len", Type("int"), ((Type("List"), "value"),),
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
                        element = ty.element if ty.name == "List" else ty
                        if element is None or element.name not in self.known_types - {"void"}:
                            raise AgError(f"host structure {name} field {field} uses an undeclared type")
                    structs[name] = dict(fields); self.known_types.add(name)
                for name, function in self.modules[module].functions.items():
                    self.export_name(name)
                    if name in funcs or name in structs or name in ("str_len", "list_len"): raise AgError(f"duplicate declaration {name}")
                    params = tuple((ty, f"arg{i}") for i, ty in enumerate(function.params))
                    funcs[name] = Function(len(funcs), name, function.returns, params,
                                           implementation=function.implementation)
                continue
            if self.accept("struct"):
                n = self.name(); self.take("{"); fields = {}
                while self.t.kind != "}":
                    ty = self.typ(); fn = self.name(); self.take(";")
                    if fn in fields: raise AgError(f"duplicate field {fn}")
                    fields[fn] = ty
                self.take("}")
                if n in structs or n in funcs: raise AgError(f"duplicate declaration {n}")
                structs[n] = fields
                self.known_types.add(n)
            else:
                rt = self.typ(); n = self.name(); self.take("("); params = []
                if self.t.kind != ")":
                    while True:
                        ty = self.typ(); pn = self.name(); params.append((ty, pn))
                        if not self.accept(","): break
                self.take(")"); body = self.block()
                body.value = (set(funcs) | {n}, set(structs))
                if n in funcs or n in structs or n in ("str_len", "list_len"): raise AgError(f"duplicate declaration {n}")
                funcs[n] = Function(len(funcs), n, rt, tuple(params), body=body)
        if "main" not in funcs or funcs["main"].body is None:
            raise AgError("program must define main()")
        if len(funcs["main"].params) > 1 or funcs["main"].returns == Type("void"):
            raise AgError("main must return a value and accept zero or one input parameter")
        return structs, funcs
    @staticmethod
    def export_name(name):
        if not name.isascii() or not name.isidentifier() or name in {
            "import", "struct", "let", "var", "if", "else", "while", "return",
            "true", "false", "int", "bool", "str", "void", "List", "str_len", "list_len", "main"
        }: raise AgError(f"invalid host export name {name}")
    def block(self):
        start = self.take("{"); out = []
        while self.t.kind != "}": out.append(self.statement())
        self.take("}"); return Stmt("block", children=out, line=start.line)
    def statement(self):
        t = self.t
        if self.accept("{"): self.i -= 1; return self.block()
        if self.t.kind in ("let", "var"):
            mutable = self.take().kind == "var"; name = self.name(); self.take(":"); typ = self.typ(); self.take("="); e = self.expr(); self.take(";")
            return Stmt("decl", (name, typ, mutable), [e], t.line)
        if self.accept("if"):
            self.take("("); cond = self.expr(); self.take(")"); yes = self.block(); no = None
            if self.accept("else"):
                no = self.statement() if self.t.kind == "if" else self.block()
            return Stmt("if", children=[cond, yes, no], line=t.line)
        if self.accept("while"):
            self.take("("); cond = self.expr(); self.take(")"); return Stmt("while", children=[cond, self.block()], line=t.line)
        if self.accept("return"):
            e = None if self.t.kind == ";" else self.expr(); self.take(";"); return Stmt("return", children=[e], line=t.line)
        e = self.expr()
        if self.accept("="):
            if e.op != "name": raise AgError(f"{t.line}:{t.col}: assignment target must be a variable")
            r = self.expr(); self.take(";"); return Stmt("assign", e.value, [r], t.line)
        if e.op != "call": raise AgError(f"{t.line}:{t.col}: only function calls may be expression statements")
        self.take(";"); return Stmt("expr", children=[e], line=t.line)
    PRE = {"||":1,"&&":2,"==":3,"!=":3,"<":4,"<=":4,">":4,">=":4,"+":5,"-":5,"*":6,"/":6,"%":6}
    def expr(self, minp=1):
        t = self.take()
        if t.kind == "-" and self.t.kind == "int" and self.t.value.lstrip("0") == "9223372036854775808":
            self.take(); e = Expr("literal", -9223372036854775808, line=t.line)
        elif t.kind in ("!", "-"): e = Expr("unary", t.kind, [self.expr(7)], t.line)
        elif t.kind == "(": e = self.expr(); self.take(")")
        elif t.kind == "int":
            digits = t.value.lstrip("0") or "0"
            if len(digits)>19 or len(digits)==19 and digits>"9223372036854775807": raise AgError(f"{t.line}:{t.col}: integer literal out of range")
            e = Expr("literal", int(digits), line=t.line)
        elif t.kind == "str": e = Expr("literal", t.value, line=t.line)
        elif t.kind in ("true", "false"): e = Expr("literal", t.kind == "true", line=t.line)
        elif t.kind == "[":
            xs = []
            if self.t.kind != "]":
                while True:
                    xs.append(self.expr())
                    if not self.accept(","): break
                    if self.t.kind == "]": break
            self.take("]"); e = Expr("list", children=xs, line=t.line)
        elif t.kind == "id":
            e = Expr("name", t.value, line=t.line)
            if t.value == "List":
                self.i -= 1; ty = self.typ(); self.take("["); self.take("]")
                e = Expr("empty", ty, [], t.line)
            elif self.accept("{"):
                pairs = []
                if self.t.kind != "}":
                    while True:
                        k = self.name(); self.take(":"); pairs.append((k, self.expr()))
                        if not self.accept(","): break
                        if self.t.kind == "}": break
                self.take("}"); e = Expr("struct", t.value, pairs, t.line)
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
            if self.accept("["):
                idx=self.expr(); self.take("]"); e=Expr("index", children=[e,idx], line=e.line); continue
            p = self.PRE.get(self.t.kind, 0)
            if p < minp: break
            op=self.take().kind; right=self.expr(p+1); e=Expr("binary", op, [e,right], e.line)
        return e


class Interpreter:
    def __init__(self, structs, funcs):
        self.structs=structs; self.steps=0; self.depth=0; self.allocated=0
        self.functions = {function.id: function for function in funcs.values()}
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
            result = self.language_value(result)
            self.check_value(rt, result)
            return result
        if body is None: raise AgError(f"function {name} has no implementation")
        env=[{}]
        for (ty,pn), val in zip(params,args): env[0][pn]=[val,False,ty]
        if self.depth >= 64: raise AgError("resource limit exceeded: maximum call depth (64)")
        self.depth += 1
        try:
            return self.call_body(name, rt, body, env)
        except AgError as exc:
            raise AgError(f"{exc}\n  in {name}()") from None
        finally:
            self.depth -= 1
    def call_body(self, name, rt, body, env):
        try: self.exec(body,env)
        except Return as r:
            if rt.name == "void":
                if r.value is not None: raise AgError(f"void function {name} cannot return a value")
            elif r.value is None: raise AgError(f"function {name} must return {rt}")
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
                if e.value in scope: return scope[e.value][0]
            raise AgError(f"line {e.line}: unknown variable {e.value}")
        if e.op == "empty": return []
        if e.op == "list":
            self.allocate(len(e.children))
            return [self.eval(x,env) for x in e.children]
        if e.op == "struct":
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
            if not isinstance(idx,int) or isinstance(idx,bool): raise AgError("list index must be int")
            if not isinstance(vals,list) or idx<0 or idx>=len(vals): raise AgError("list index out of range")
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
                if type(a)!=type(b): raise AgError("equality operands must have matching types")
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
    def exec(self,s,env):
        self.tick(s.line)
        if s.op=="block":
            env.append({})
            try:
                for x in s.children: self.exec(x,env)
            finally: env.pop()
        elif s.op=="decl":
            name,ty,mutable=s.value; v=self.eval(s.children[0],env)
            self.check_value(ty,v)
            if any(name in scope for scope in env): raise AgError(f"duplicate or shadowed name {name}")
            env[-1][name]=[v,mutable,ty]
        elif s.op=="assign":
            for scope in reversed(env):
                if s.value in scope:
                    cell=scope[s.value]
                    if not cell[1]: raise AgError(f"cannot assign immutable variable {s.value}")
                    v=self.eval(s.children[0],env); self.check_value(cell[2],v); cell[0]=v; return
            raise AgError(f"unknown variable {s.value}")
        elif s.op=="expr": self.eval(s.children[0],env)
        elif s.op=="return": raise Return(None if s.children[0] is None else self.eval(s.children[0],env))
        elif s.op=="if":
            if self.require_bool(self.eval(s.children[0],env)): self.exec(s.children[1],env)
            elif s.children[2] is not None: self.exec(s.children[2],env)
        elif s.op=="while":
            while self.require_bool(self.eval(s.children[0],env)): self.exec(s.children[1],env)
    def check_value(self,ty,v):
        valid = {"int":lambda:isinstance(v,int) and not isinstance(v,bool),"bool":lambda:isinstance(v,bool),"str":lambda:isinstance(v,str)}
        if ty.name in valid and not valid[ty.name](): raise AgError(f"expected {ty}")
        if ty.name == "int": self.checked(v)
        if ty.name == "void" and v is not None: raise AgError("expected void")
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
        if isinstance(value, tuple):
            return HostStruct(value[0], {key: self.host_value(item) for key, item in value[1].items()})
        if isinstance(value, list): return [self.host_value(item) for item in value]
        return value
    def language_value(self, value):
        self.tick(1)
        if isinstance(value, HostStruct):
            self.allocate(len(value.fields))
            return (value.name, {key: self.language_value(item) for key, item in value.fields.items()})
        if isinstance(value, list):
            self.allocate(len(value))
            return [self.language_value(item) for item in value]
        if isinstance(value, str): self.allocate(len(value.encode("utf-8")))
        elif value is not None and type(value) not in (int, bool): raise AgError("unsupported host result")
        return value

    def input_value(self, ty, value, path="input"):
        self.tick(1)
        if ty.name in self.structs:
            if type(value) is not dict: raise AgError(f"{path}: expected {ty} object")
            fields = self.structs[ty.name]
            if set(value) != set(fields):
                raise AgError(f"{path}: expected fields {', '.join(fields)} for {ty}")
            self.allocate(len(fields))
            return (ty.name, {name: self.input_value(field_type, value[name], f"{path}.{name}")
                              for name, field_type in fields.items()})
        if ty.name == "List":
            if type(value) is not list: raise AgError(f"{path}: expected {ty}")
            self.allocate(len(value))
            return [self.input_value(ty.element, item, f"{path}[{index}]")
                    for index, item in enumerate(value)]
        expected = {"int": int, "bool": bool, "str": str}[ty.name]
        if type(value) is not expected: raise AgError(f"{path}: expected {ty}")
        try:
            return self.language_value(value) if ty.name == "str" else self.checked(value) if ty.name == "int" else value
        except AgError as exc:
            raise AgError(f"{path}: {exc}") from None

    def output_value(self, value):
        self.tick(1)
        if isinstance(value, tuple):
            return {name: self.output_value(item) for name, item in value[1].items()}
        if isinstance(value, list): return [self.output_value(item) for item in value]
        return value


class Return(Exception):
    def __init__(self,value): self.value=value


class Checker:
    """Static validation pass; execution is only started after this succeeds."""
    def __init__(self, structs, funcs): self.structs, self.funcs = structs, funcs; self.line = 1
    def check(self):
        for name, fields in self.structs.items():
            for ty in fields.values(): self.type_exists(ty)
        for name, function in self.funcs.items():
            if function.builtin: continue
            rt, params, body = function.returns, function.params, function.body
            if body is None:
                self.type_exists(rt, allow_void=True)
                for ty, _ in params: self.type_exists(ty)
                continue
            self.line = body.line
            self.visible_funcs, self.visible_structs = body.value
            self.type_exists(rt, allow_void=True)
            env=[{pn:(ty,False) for ty,pn in params}]
            if len(env[0]) != len(params): raise AgError(f"duplicate parameter in {name}")
            for ty,pn in params:
                self.type_exists(ty)
                if pn in self.funcs or pn in self.structs or pn in ("str_len","list_len"):
                    raise AgError(f"parameter {pn} hides a global name")
            self.stmt(body,env,rt)
            if rt.name != "void" and not self.returns(body): raise AgError(f"function {name} may not return {rt}")
    def type_exists(self, ty, allow_void=False):
        if ty.name == "void" and allow_void: return
        if ty.name not in ("int","bool","str") and ty.name not in self.structs and ty.name != "List": raise AgError(f"unknown type {ty}")
        if ty.name == "List":
            if not ty.element or ty.element.name not in ("int","bool","str") and ty.element.name not in self.structs: raise AgError(f"invalid list type {ty}")
    def returns(self,s):
        return s.op=="return" or s.op=="block" and any(self.returns(x) for x in s.children) or s.op=="if" and s.children[2] is not None and self.returns(s.children[1]) and self.returns(s.children[2])
    def stmt(self,s,env,rt):
        self.line = s.line
        if s.op=="block":
            env.append({})
            for x in s.children: self.stmt(x,env,rt)
            env.pop()
        elif s.op=="decl":
            n,t,_=s.value; self.type_exists(t); actual=self.expr(s.children[0],env)
            self.same(t,actual,s.line)
            if any(n in scope for scope in env) or n in self.funcs or n in self.structs or n in ("str_len","list_len"): raise AgError(f"line {s.line}: duplicate or shadowed name {n}")
            env[-1][n]=(t,s.value[2])
        elif s.op=="assign":
            found=next((scope[s.value] for scope in reversed(env) if s.value in scope),None)
            if found is None: raise AgError(f"line {s.line}: unknown variable {s.value}")
            if not found[1]: raise AgError(f"line {s.line}: cannot assign immutable variable {s.value}")
            self.same(found[0],self.expr(s.children[0],env),s.line)
        elif s.op=="expr": self.expr(s.children[0],env)
        elif s.op=="return":
            actual=Type("void") if s.children[0] is None else self.expr(s.children[0],env)
            if rt.name == "void" and s.children[0] is not None: raise AgError(f"line {s.line}: void return must not have a value")
            self.same(rt,actual,s.line)
        elif s.op=="if" or s.op=="while":
            self.same(Type("bool"),self.expr(s.children[0],env),s.line); self.stmt(s.children[1],env,rt)
            if s.op=="if" and s.children[2] is not None: self.stmt(s.children[2],env,rt)
    def same(self,a,b,line):
        if a!=b: raise AgError(f"line {line}: expected {a}, got {b}")
    def expr(self,e,env):
        self.line = e.line
        if e.op=="empty": self.type_exists(e.value); return e.value
        if e.op=="literal":
            return Type("bool") if isinstance(e.value,bool) else Type("int") if isinstance(e.value,int) else Type("str")
        if e.op=="name":
            for scope in reversed(env):
                if e.value in scope: return scope[e.value][0]
            raise AgError(f"line {e.line}: unknown variable {e.value}")
        if e.op=="struct":
            if e.value not in self.visible_structs: raise AgError(f"line {e.line}: structure {e.value} must be declared before use")
            expected=self.structs[e.value]; given={}
            for n,x in e.children:
                if n in given or n not in expected: raise AgError(f"line {e.line}: duplicate or unknown field {n}")
                given[n]=self.expr(x,env)
            if set(given)!=set(expected): raise AgError(f"line {e.line}: incomplete {e.value} literal")
            for n,t in expected.items(): self.same(t,given[n],e.line)
            return Type(e.value)
        if e.op=="list":
            if not e.children: raise AgError(f"line {e.line}: empty lists require List<T>[]")
            elem=self.expr(e.children[0],env)
            if elem.name in ("void","List"): raise AgError(f"line {e.line}: unsupported list element type {elem}")
            for x in e.children[1:]: self.same(elem,self.expr(x,env),e.line)
            return Type("List",elem)
        if e.op=="field":
            t=self.expr(e.children[0],env)
            if t.name not in self.structs or e.value not in self.structs[t.name]: raise AgError(f"line {e.line}: unknown field {e.value} on {t}")
            return self.structs[t.name][e.value]
        if e.op=="index":
            t=self.expr(e.children[0],env); self.same(Type("int"),self.expr(e.children[1],env),e.line)
            if t.name!="List": raise AgError(f"line {e.line}: indexing requires a list")
            return t.element
        if e.op=="call":
            if e.value.op!="name": raise AgError(f"line {e.line}: invalid function call")
            n=e.value.value; args=[self.expr(x,env) for x in e.children]
            if n in ("str_len","list_len"):
                ok=len(args)==1 and (args[0].name==("str" if n=="str_len" else "List"))
                if not ok: raise AgError(f"line {e.line}: invalid arguments to {n}")
                e.function_id = self.funcs[n].id
                return Type("int")
            if n not in self.visible_funcs: raise AgError(f"line {e.line}: function {n} must be declared before use")
            function = self.funcs[n]
            rt,params=function.returns,function.params
            if len(args)!=len(params): raise AgError(f"line {e.line}: wrong argument count for {n}")
            for actual,(expected,_) in zip(args,params): self.same(expected,actual,e.line)
            e.function_id = function.id
            return rt
        if e.op=="unary":
            t=self.expr(e.children[0],env); want=Type("bool") if e.value=="!" else Type("int"); self.same(want,t,e.line); return want
        if e.op=="binary":
            op=e.value; a=self.expr(e.children[0],env); b=self.expr(e.children[1],env)
            if op in ("&&","||"): self.same(Type("bool"),a,e.line); self.same(a,b,e.line); return Type("bool")
            if op in ("==","!="):
                self.same(a,b,e.line)
                if not self.comparable(a): raise AgError(f"line {e.line}: {a} does not support equality")
                return Type("bool")
            if op=="+" and a.name==b.name=="str": return Type("str")
            self.same(Type("int"),a,e.line); self.same(a,b,e.line)
            return Type("bool") if op in ("<","<=",">",">=") else Type("int")
        raise AgError(f"line {e.line}: unsupported expression {e.op}")
    def comparable(self,ty):
        if ty.name in ("int","bool","str"): return True
        return ty.name in self.structs and all(self.comparable(t) for t in self.structs[ty.name].values())


_NO_INPUT = object()


def run(source: str, *, input: object = _NO_INPUT,
        modules: Mapping[str, HostModule] | None = None) -> object:
    """Execute one step; structures cross the entry boundary as dictionaries."""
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
        phase = "runtime"
        interpreter = Interpreter(structs, funcs)
        entry = funcs["main"]
        if bool(entry.params) != (input is not _NO_INPUT):
            raise AgError("main requires input" if entry.params else "main does not accept input")
        args = [interpreter.input_value(entry.params[0][0], input)] if entry.params else []
        return interpreter.output_value(interpreter.call(entry.id, args))
    except AgError as exc:
        line = checker.line if checker else parser.t.line if parser else 1
        raise AgError(f"{phase} error (near line {line}): {exc}") from None
    except RecursionError:
        raise AgError(f"{phase} resource error: source or value nesting is too deep") from None


def read_input(path):
    """Read a bounded JSON value, with '-' selecting standard input."""
    if path == "-":
        text = sys.stdin.read(1_000_001)
    else:
        with open(path, "r", encoding="utf-8") as stream:
            text = stream.read(1_000_001)
    if len(text) > 1_000_000: raise AgError("input exceeds 1,000,000 characters")
    def object_fields(pairs):
        result = {}
        for name, value in pairs:
            if name in result: raise AgError(f"duplicate input field {name}")
            result[name] = value
        return result
    def invalid_constant(value):
        raise AgError(f"invalid JSON constant {value}")
    try:
        return json.loads(text, object_pairs_hook=object_fields, parse_constant=invalid_constant)
    except (ValueError, RecursionError) as exc:
        raise AgError(f"invalid JSON input: {exc}") from None


def main():
    parser=argparse.ArgumentParser(description="Run an AgLang .ag source file")
    parser.add_argument("file", help="AgLang source file (.ag)")
    parser.add_argument("--input", metavar="JSON_FILE", help="input JSON file, or - for stdin")
    args=parser.parse_args()
    if not args.file.endswith(".ag"):
        parser.error("source files must use the .ag extension")
    try:
        with open(args.file,"r",encoding="utf-8") as f: source=f.read()
        kwargs = {} if args.input is None else {"input": read_input(args.input)}
        result=run(source, **kwargs)
        print(json.dumps(result, ensure_ascii=True))
        return 0
    except (AgError, OSError, UnicodeError) as exc:
        print(f"AgLang error: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__": raise SystemExit(main())
