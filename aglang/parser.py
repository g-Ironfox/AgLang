"""Source declarations, library includes and expression parsing."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

from .ast import Expr, Stmt
from .checker import Checker
from .errors import AgError
from .flow import Instruction
from .lexer import KEYWORDS, lex
from .numeric import ALIASES, ASSIGNMENTS, NUMERIC, SPECIFIERS, checked, integer_literal, integer_type, real_value
from .types import AgType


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
    code: tuple[Instruction, ...] = ()


class StructTable(dict):
    """Keep declared tags separate from completed object layouts."""
    def __init__(self):
        super().__init__()
        self.declared = set()


class Parser:
    def __init__(self, source: str, modules=None, libraries=None):
        self.structs = StructTable()
        self.ts = lex(source); self.i = 0; self.known_types = SPECIFIERS | ALIASES.keys() | {"bool", "float", "double", "void"}
        self.modules = modules or {}; self.included_modules = set()
        self.libraries = libraries or {}
        self.included_libraries = set()
        self.library_stack = []
        self.source_size = len(source)
        self.aliases = {key: AgType(name) for key, name in ALIASES.items()}
        self.enums = {}
        self.prototypes = {}
        self.tags = {}
        self.local_tags = None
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
        if t.value in SPECIFIERS or t.value in ALIASES or t.value in {"int", "bool", "char", "float", "double", "void", "Array", "Pointer", "Null", "strlen", "strcmp"}:
            raise AgError(f"{t.line}:{t.col}: reserved name {t.value}")
        return t.value
    def is_type_start(self):
        return self.t.kind in ("const", "struct", "enum") or (self.t.kind == "id" and self.t.value in self.known_types)
    def qualifier(self):
        found = False
        while self.accept("const"): found = True
        return found
    def declarator(self, base=None, *, abstract=False, parameter=False, function=False):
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
            if function and self.t.kind == "(":
                self.take("("); params = []
                if self.t.value == "void" and self.ts[self.i+1].kind == ")": self.take()
                elif self.t.kind != ")":
                    while True:
                        params.append(self.declarator(parameter=True))
                        if not self.accept(","): break
                self.take(")")
                ops.append(("Function", params, False))
            while self.accept("["):
                fixed = parameter and not ops and self.qualifier()
                length = None if self.t.kind == "]" else self.expr()
                self.take("]")
                ops.append(("Array", length, fixed))
            ops.extend(reversed(stars))
            return name, ops

        ty = base or self.base_type()
        name, ops = operators()
        if function:
            if not ops or ops[0][0] != "Function": raise AgError("expected a function declarator")
            params = ops.pop(0)[1]
        for kind, length, const in reversed(ops):
            if kind == "Function": raise AgError("function pointers are not supported")
            ty = AgType(kind, ty, length, const)
        if function: return ty, name, params
        return ty, name

    def base_type(self):
        const = self.qualifier()
        if self.t.kind == "id" and self.t.value in SPECIFIERS:
            parts = []
            while self.t.kind == "id" and self.t.value in SPECIFIERS:
                parts.append(self.take().value)
                const = self.qualifier() or const
            return AgType(integer_type(parts), const=const)
        tag = self.take().kind if self.t.kind in ("struct", "enum") else None
        token = self.take("id"); n = token.value
        if tag == "struct":
            if n not in self.tags:
                self.export_name(n)
                self.declare_tag(n)
            return AgType(self.tags[n], const=self.qualifier() or const)
        if tag == "enum" and n not in self.enum_tags: raise AgError(f"unknown enum {n}")
        if n not in self.known_types: raise AgError(f"{token.line}:{token.col}: type {n} must be declared before use")
        ty = deepcopy(self.aliases[n]) if n in self.aliases else AgType(n)
        return ty.qualified() if self.qualifier() or const else ty

    def program(self):
        structs = self.structs
        text = AgType("Pointer", AgType("char", const=True))
        funcs = {
            "strlen": Function(0, "strlen", AgType("unsigned long"), ((text, "s"),), builtin=True),
            "strcmp": Function(1, "strcmp", AgType("int"), ((text, "a"), (text, "b")), builtin=True),
        }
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
                        if not isinstance(element, AgType) or element.name not in (self.known_types | NUMERIC) - {"void"}:
                            raise AgError(f"host structure {name} field {field} uses an undeclared type")
                    structs[name] = dict(fields); self.known_types.add(name); self.tags[name] = name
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
            rt, n, params = self.declarator(function=True)
            if self.library_stack and n == "main": raise AgError("library cannot define main")
            if n in self.known_types or n in self.enums or (n in funcs and (self.t.kind != ";" or funcs[n].body is None)):
                raise AgError(f"duplicate declaration {n}")
            if self.t.kind == ";" or n in self.prototypes:
                checker = Checker(structs, funcs)
                def signature(result, arguments):
                    if result.name != "void": result = checker.resolve(deepcopy(result), [], indirect=True)
                    return result, tuple(checker.parameter_type(deepcopy(t), [], prototype=True).qualified(False)
                                         for t, _ in arguments)
                current = signature(rt, params)
                previous = (signature(funcs[n].returns, funcs[n].params) if n in funcs
                            else self.prototypes.setdefault(n, current))
                if previous != current: raise AgError(f"conflicting declaration for {n}")
                if self.accept(";"): continue
            if any(name is None for _, name in params): raise AgError("definition requires named parameters")
            complete = set(structs)
            body = self.block()
            body.value = (set(funcs) | set(self.prototypes) | {n}, complete)
            library = self.library_stack[-1] if self.library_stack else None
            funcs[n] = Function(len(funcs), n, rt, tuple(params), body=body, library=library)

    def tag_definition(self):
        return self.t.kind in ("struct", "enum") and (self.ts[self.i+1].kind == "{" or
            (self.ts[self.i+1].kind == "id" and self.ts[self.i+2].kind in ("{", ";")))

    def declare_tag(self, name):
        if name in self.enum_tags or (name in self.known_types and name not in self.tags):
            raise AgError(f"conflicting tag {name}")
        key = name
        if self.local_tags is not None:
            if name in self.local_tags: return self.tags[name]
            self.local_tags.add(name)
            self.anon += 1
            key = f"@{name}.{self.anon}"
            self.aliases[name] = AgType(key)
        self.tags[name] = key
        self.known_types.add(name)
        self.structs.declared.add(key)
        return key

    def define_tag(self):
        kind = self.take().kind
        if self.t.kind == "{":
            self.anon += 1
            name = f"@anonymous{self.anon}"
        else: name = self.name()
        if kind == "enum":
            if name in self.known_types: raise AgError(f"duplicate declaration {name}")
            self.known_types.add(name)
            self.enum_tags.add(name); self.aliases[name] = AgType.int()
            self.take("{"); value = -1
            while True:
                key = self.name()
                if key in self.enums or key in self.known_types: raise AgError(f"duplicate enumerator {key}")
                if self.accept("="): value = checked(Checker(self.structs, {}).constant(self.expr(self.ASSIGN), []))
                else: value = checked(value + 1)
                self.enums[key] = value
                if not self.accept(",") or self.t.kind == "}": break
            self.take("}")
            return AgType.int()
        name = self.declare_tag(name)
        if self.t.kind == ";": return AgType(name)
        if name in self.structs: raise AgError(f"duplicate declaration {name}")
        self.take("{"); fields = {}
        while self.t.kind != "}":
            base = self.base_type()
            while True:
                ty, field = self.declarator(base)
                element = ty
                while element.name == "Array": element = element.element
                if element.name in self.structs.declared and element.name not in self.structs:
                    raise AgError(f"recursive value field {name}.{field} requires a pointer")
                if field in fields: raise AgError(f"duplicate field {field}")
                fields[field] = ty
                if not self.accept(","): break
            self.take(";")
        self.take("}"); self.structs[name] = fields
        return AgType(name)

    def typedef(self):
        if self.tag_definition(): base = self.define_tag()
        else: base = self.base_type()
        while True:
            ty, name = self.declarator(base)
            if name in self.known_types and self.aliases.get(name, AgType(name)) != ty:
                raise AgError(f"conflicting typedef {name}")
            self.aliases[name] = ty; self.known_types.add(name)
            if not self.accept(","): break
        self.take(";")
        return base

    @staticmethod
    def export_name(name):
        if not name.isascii() or not name.isidentifier() or name in KEYWORDS or name in SPECIFIERS or name in ALIASES or name in {
            "struct", "const", "if", "else", "while", "for",
            "break", "continue", "return", "true", "false", "int", "bool", "char", "float", "double", "void",
            "Array", "Pointer", "Null", "NULL", "alloc", "free", "sizeof", "strlen", "strcmp", "main"
        }: raise AgError(f"invalid host export name {name}")
    def block(self):
        start = self.take("{"); out = []
        saved_tags, self.local_tags = self.local_tags, set()
        outer = self.known_types, self.aliases, self.enums, self.tags, self.enum_tags
        self.known_types, self.aliases, self.enums, self.tags, self.enum_tags = (x.copy() for x in outer)
        while self.t.kind != "}": out.append(self.statement())
        self.known_types, self.aliases, self.enums, self.tags, self.enum_tags = outer
        self.local_tags = saved_tags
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
            base = self.typedef()
            return Stmt("complete" if base.name in self.structs else "empty", base.name, line=t.line)
        if self.tag_definition():
            base = self.define_tag()
            marker = Stmt("complete" if base.name in self.structs else "empty", base.name, line=t.line)
            if self.accept(";"): return marker
            result = self.declaration(base); self.take(";")
            return Stmt("decls", children=[marker, result], line=t.line)
        if self.accept("do"):
            body = self.statement(); self.take("while"); self.take("(")
            cond = self.expr(); self.take(")"); self.take(";")
            return Stmt("do", children=[cond, body], line=t.line)
        if self.accept("goto"):
            name = self.name(); self.take(";")
            return Stmt("goto", name, line=t.line)
        if self.accept("switch"):
            self.take("("); key = self.expr(); self.take(")")
            return Stmt("switch", children=[key, self.statement()], line=t.line)
        if t.kind in ("case", "default") or (t.kind == "id" and self.ts[self.i+1].kind == ":"):
            if t.kind == "id": op, key = "label", self.name()
            else:
                op = "case"; self.take()
                key = self.expr(self.CONDITIONAL) if t.kind == "case" else None
            self.take(":")
            child = Stmt("empty", line=t.line) if self.t.kind == "}" else self.statement()
            return Stmt(op, key, [child], t.line)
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
            self.take(); e = Expr("literal", -9223372036854775808, line=t.line, precision="long")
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
            e = (Expr("alloc", self.declarator(abstract=True)[0], line=t.line) if t.kind == "alloc"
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
        elif t.kind == "int":
            value, kind = integer_literal(t.value)
            e = Expr("literal", value, line=t.line, precision=kind)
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
