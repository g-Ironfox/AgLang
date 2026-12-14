"""Static semantics, type conversions and function binding."""
from __future__ import annotations

from dataclasses import replace

from .ast import Expr
from .errors import AgError
from .flow import Flow
from .numeric import (COMPARISONS, INTEGRAL, INTEGER_OPS, NUMERIC, REAL, WIDTH, arithmetic,
                      common_type, convert_value, integer_unary, promote)
from .types import AgType, writable


class Checker:
    """Static validation pass; execution is only started after this succeeds."""
    def __init__(self, structs, funcs):
        self.library = None
        self.visible_funcs, self.visible_structs = set(), set(structs)
        self.structs, self.funcs = structs, funcs; self.line = 1; self.loop_depth = 0; self.switches = []; self.sizes = {}
    def constant(self, e, env):
        # Use the same promotions and checked operations as runtime expressions.
        ty = self.expr(e, env)
        if ty.name not in INTEGRAL:
            raise AgError("expected an integer constant expression")
        return int(self.fold(e))

    def fold(self, e):
        if e.op == "literal": return e.value
        if e.op in ("cast", "convert") and e.value.name in NUMERIC:
            value = self.fold(e.children[0])
            if e.value.name in INTEGRAL and type(value) is float: value = int(value)
            return convert_value(value, e.value.name)
        if e.op == "conditional":
            return self.fold(e.children[1 if self.fold(e.children[0]) else 2])
        if e.op == "unary" and e.value == "!": return not self.fold(e.children[0])
        if e.op == "binary":
            left, right = e.children
            if e.value == "&&": return self.fold(left) and self.fold(right)
            if e.value == "||": return self.fold(left) or self.fold(right)
            if e.value in COMPARISONS: return COMPARISONS[e.value](self.fold(left), self.fold(right))
        if e.op == "unary" and e.value in ("+", "-", "~"):
            value = self.fold(e.children[0])
            if type(value) is float: return -value if e.value == "-" else value
            return integer_unary(e.value, value, e.precision)
        if e.op == "binary" and e.value in INTEGER_OPS:
            return arithmetic(e.value, self.fold(e.children[0]), self.fold(e.children[1]), e.precision)
        raise AgError("expected an integer constant expression")

    def resolve(self, ty, env, *, incomplete=False, indirect=False):
        if isinstance(ty, AgType) and ty.name in ("Array", "Pointer"):
            element = self.resolve(ty.element, env, indirect=ty.name == "Pointer")
            if isinstance(ty.length, Expr) and ty.length.op == "literal" and type(ty.length.value) is bool:
                raise AgError("expected an integer array length")
            length = self.constant(ty.length, env) if isinstance(ty.length, Expr) else ty.length
            ty = replace(ty, element=element, length=length)
            if incomplete and ty.name == "Array" and length is None: return ty
        self.type_exists(ty, indirect=indirect)
        return ty

    def parameter_type(self, ty, env, *, prototype=False):
        fixed = ty.name == "Array" and ty.const
        if fixed: ty = replace(ty, const=False)
        ty = self.resolve(ty, env, incomplete=True, indirect=(prototype or ty.name == "Pointer"))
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
                self.visible_structs = set(self.structs)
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
            if rt.name != "void": rt = self.resolve(rt, [])
            if rt.name == "Array": raise AgError("functions cannot return arrays")
            env = [{}]
            resolved = []
            for ty, pn in params:
                ty = self.parameter_type(ty, env)
                resolved.append((ty, pn))
                env[0][pn] = ty
            self.funcs[name] = replace(function, returns=rt, params=tuple(resolved))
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
            self.visible_structs = self.visible_structs.copy()
            env = [{pn: ty for ty, pn in function.params}]
            for statement in body.children: self.stmt(statement, env, rt)
            flow = Flow(body)
            self.funcs[name] = replace(function, code=tuple(flow.code))
            if rt.name != "void" and flow.falls_through(self.fold): raise AgError(f"function {name} may not return {rt}")
    def type_exists(self, ty, allow_void=False, *, indirect=False):
        if not isinstance(ty, AgType): raise AgError("expected an AgType declaration")
        if type(ty.const) is not bool: raise AgError("const must be bool")
        if ty.const and ty.name == "Array": raise AgError("qualify the array element type")
        if ty.name == "Array":
            if type(ty.length) is not int or not 1 <= ty.length <= 1_000_000:
                raise AgError("expected a positive fixed array length")
        elif ty.length is not None: raise AgError("only arrays have a length")
        if ty.name == "void" and allow_void and ty.element is None: return
        if ty.name in getattr(self.structs, "declared", ()) and ty.name not in self.visible_structs:
            if indirect and ty.element is None: return
            raise AgError(f"incomplete type {ty}")
        if ty.name not in NUMERIC and ty.name not in ("Array", "Pointer") and ty.name not in self.structs: raise AgError(f"unknown type {ty}")
        if ty.name in ("Array", "Pointer"):
            if ty.element is None: raise AgError(f"invalid compound type {ty}")
            self.type_exists(ty.element, indirect=ty.name == "Pointer")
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
            elif value_type.name not in self.structs and value_type.name not in NUMERIC and value_type.name != "void":
                raise AgError(f"type {value_type} cannot cross the Python boundary")

        visit(ty)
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
        elif s.op == "complete": self.visible_structs.add(s.value)
        elif s.op == "label": self.stmt(s.children[0], env, rt)
        elif s.op == "goto": return
        elif s.op == "switch":
            self.switches.append(self.integer_expr(s.children[0], env))
            self.scoped_stmt(s.children[1], env, rt)
            self.switches.pop()
        elif s.op == "case":
            if not self.switches: raise AgError("case or default outside switch")
            if s.value is not None:
                s.value = convert_value(self.constant(s.value, env), self.switches[-1].name)
            self.stmt(s.children[0], env, rt)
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
            if s.op == "break" and self.switches: return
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
        return self.coerce(e, actual, AgType(promote(actual.name)))

    def common_numeric(self, left, right, a, b):
        ty = AgType(common_type(a.name, b.name))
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
        elif ty.name in INTEGRAL: size = WIDTH[ty.name] // 8
        elif ty.name == "float": size = 4
        elif ty.name in ("Pointer", "Null", "double"): size = 8
        else: raise AgError("sizeof requires a value type")
        if size >= 2**63: raise AgError("sizeof overflow")
        return size

    def lvalue(self, e, env, line, *, address=False):
        if e.op == "compound_literal" and e.value.name == "Array": return self.expr(e, env)
        if e.op == "string" and address: return self.expr(e, env)
        if e.op == "name":
            for depth in reversed(range(len(env))):
                if e.value in env[depth]:
                    ty = env[depth][e.value]
                    e.binding = depth, ty
                    return ty
            raise AgError(f"line {line}: unknown variable {e.value}")
        if e.op == "field":
            base = self.lvalue(e.children[0], env, line, address=address)
            if base.name not in self.structs or e.value not in self.structs[base.name]:
                raise AgError(f"line {line}: unknown field {e.value} on {base}")
            return base.member(self.structs[base.name][e.value])
        if e.op == "index":
            base_type = self.expr(e.children[0], env)
            if base_type.name == "Pointer":
                self.type_exists(base_type.element)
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
            e.precision = "unsigned long"
            return AgType(e.precision)
        if e.op == "decay": return AgType("Pointer", self.expr(e.children[0], env).element)
        if e.op == "null": return AgType("Null")
        if e.op == "address": return AgType("Pointer", self.lvalue(e.children[0], env, e.line, address=True))
        if e.op == "deref":
            ty = self.converted(e.children[0], env)
            if ty.name != "Pointer": raise AgError(f"line {e.line}: dereference requires a typed pointer")
            self.type_exists(ty.element)
            return ty.element
        if e.op == "alloc":
            e.value = self.resolve(e.value, env)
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
        if e.op=="name": return self.lvalue(e, env, e.line)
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
            if t.name == "Pointer":
                self.type_exists(t.element)
                e.op = "pointer_index"
            elif t.name == "Array": e.value = t.length
            else: raise AgError(f"line {e.line}: indexing requires an array or pointer")
            return t.element
        if e.op=="call":
            if e.value.op!="name": raise AgError(f"line {e.line}: invalid function call")
            n=e.value.value
            if n not in self.visible_funcs: raise AgError(f"line {e.line}: function {n} must be declared before use")
            function = self.funcs[n]
            rt,params=function.returns,function.params
            self.type_exists(rt, allow_void=True)
            if len(e.children)!=len(params): raise AgError(f"line {e.line}: wrong argument count for {n}")
            for argument,(expected,_) in zip(e.children,params):
                self.type_exists(expected)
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
                    self.type_exists(target.element)
                    if e.value not in ("++", "--", "+=", "-="): raise AgError("invalid pointer update")
                    if e.op == "assign": self.integer_expr(e.children[1], env)
                else:
                    if target.name not in NUMERIC or target.name == "bool": raise AgError("invalid update target")
                    if e.op == "assign":
                        rhs = e.children[1]; actual = self.expr(rhs, env)
                        if actual.name not in NUMERIC: raise AgError("expected numeric operand")
                        if e.value not in ("+=", "-=", "*=", "/=") and (target.name in REAL or actual.name in REAL):
                            raise AgError("expected integer operands")
                        shift = e.value in ("<<=", ">>=")
                        e.precision = promote(target.name) if shift else common_type(target.name, actual.name)
                        self.coerce(rhs, actual, AgType(promote(actual.name) if shift else e.precision))
                    else:
                        e.precision = promote(target.name)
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
            e.precision = promote(ty.name)
            return self.coerce(child, ty, AgType(e.precision))
        if e.op=="binary":
            op = e.value
            left, right = e.children
            if op in ("&&", "||"):
                self.condition(left, env); self.condition(right, env); return AgType.bool()
            a, b = (self.converted(child, env) for child in e.children)
            if a.name in NUMERIC and b.name in NUMERIC:
                if op in ("<<", ">>"):
                    if a.name not in INTEGRAL or b.name not in INTEGRAL: raise AgError("expected integer operands")
                    e.precision = promote(a.name)
                    self.coerce(right, b, AgType(promote(b.name)))
                    return self.coerce(left, a, AgType(e.precision))
                ty = self.common_numeric(left, right, a, b)
                if op in ("==", "!=", "<", "<=", ">", ">="): return AgType.bool()
                if ty.name in REAL:
                    if op not in ("+", "-", "*", "/"): raise AgError("expected integer operands")
                e.precision = ty.name
                return ty
            if a.name in INTEGRAL: a = self.coerce(left, a, AgType(promote(a.name)))
            if b.name in INTEGRAL: b = self.coerce(right, b, AgType(promote(b.name)))
            if op in ("+", "-"):
                for operand in (a, b):
                    if operand.name == "Pointer": self.type_exists(operand.element)
            if op in ("+", "-") and a.name == "Pointer" and b.name in INTEGRAL: return a
            if op == "+" and a.name in INTEGRAL and b.name == "Pointer": return b
            if a.name == b.name == "Pointer" and b.element.accepts_target(a.element): a, b = b, a
            if op in ("-", "<", "<=", ">", ">=") and a.name == b.name == "Pointer":
                self.same(a, b, e.line)
                return AgType("long" if op == "-" else "bool")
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
