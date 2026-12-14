"""Evaluate checked code in a per-call execution context."""
from __future__ import annotations

from .errors import AgError
from .memory import Cell, Location
from .numeric import INTEGER_OPS, REAL, arithmetic, checked, convert_value, integer_unary, real_value
from .vm import AgRef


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
            return convert_value(self.eval(e.children[0], env), e.value.name)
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
            return integer_unary(e.value, v)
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
            if op in INTEGER_OPS: return arithmetic(op, a, b)
            return {"<":lambda:a<b,"<=":lambda:a<=b,">":lambda:a>b,">=":lambda:a>=b}[op]()
        raise AgError(f"unsupported expression {e.op}")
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
                value = arithmetic(op, old, rhs)
                if e.precision in REAL: value = real_value(value, e.precision)
                value = convert_value(value, e.numeric_target)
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
        if ty.name == "int": checked(v)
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
