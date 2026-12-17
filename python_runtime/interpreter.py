"""Evaluate checked code in a per-call execution context."""
from __future__ import annotations

from aglang.errors import AgError
from .memory import Cell, Location, storage_units
from .runtime_limits import (MAX_ALLOCATION_WORK, MAX_EXECUTION_FUEL,
                             MAX_SINGLE_ALLOCATION, MAX_CALL_DEPTH, MAX_LOCAL_SLOTS)
from aglang.numeric import COMPARISONS, INTEGRAL, INTEGER_OPS, REAL, arithmetic, checked, convert_value, integer_unary, real_value
from .vm import AgRef


def _type_storage_units(ty, structs):
    if ty.name == "Array": return ty.length * _type_storage_units(ty.element, structs)
    if ty.name in structs:
        return sum(_type_storage_units(field, structs) for field in structs[ty.name].values())
    return 1


def _function_local_units(function, structs):
    width = lambda ty: _type_storage_units(ty, structs)
    slots = sum(width(ty) for ty, _ in function.params)
    declared = set()
    switches = 0
    for instruction in function.code:
        if instruction.op == "decl":
            name, ty = instruction.value
            key = (len(instruction.scopes), name, tuple(map(id, instruction.scopes)))
            if key not in declared:
                declared.add(key)
                slots += width(ty)
        elif instruction.op == "switch":
            switches += 1
    return slots + switches


class Interpreter:
    def __init__(self, vm):
        self.vm = vm
        self.structs = vm.program._structs
        self.functions = vm._functions
        self.steps = self.depth = self.allocated = 0

    @staticmethod
    def size(value):
        return storage_units(value)

    @staticmethod
    def leave_scope(env):
        for cell in env.pop().values(): cell.release()
    def zero_value(self, ty):
        if ty.name in REAL: return 0.0
        if ty.name == "bool": return False
        if ty.name in INTEGRAL: return 0
        if ty.name == "Array":
            return [self.zero_value(ty.element) for _ in range(ty.length)]
        if ty.name == "Pointer": return None
        fields = self.structs[ty.name]
        return (ty.name, {key: self.zero_value(field) for key, field in fields.items()})
    def tick(self, line):
        self.steps += 1
        if self.steps > MAX_EXECUTION_FUEL: raise AgError(f"line {line}: execution limit exceeded")
    def allocate(self, size):
        self.allocated += size
        if size > MAX_SINGLE_ALLOCATION or self.allocated > MAX_ALLOCATION_WORK:
            raise AgError("resource limit exceeded: allocation work")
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
        if _function_local_units(function, self.structs) > MAX_LOCAL_SLOTS:
            raise AgError("local limit exceeded")
        env=[{}]
        if self.depth >= MAX_CALL_DEPTH: raise AgError("resource limit exceeded: maximum call depth (64)")
        for (_,pn), val in zip(params,args): env[0][pn]=Cell(val)
        self.depth += 1
        try:
            return self.call_body(name, rt, function.code, env)
        except AgError as exc:
            origin = f" ({function.library}.h)" if function.library else ""
            raise AgError(f"{exc}\n  in {name}(){origin}") from None
        finally:
            self.depth -= 1
            self.leave_scope(env)
    def call_body(self, name, rt, code, env):
        active, pc = (), 0
        try:
            while pc < len(code):
                ins = code[pc]
                self.tick(ins.line)
                # A jump retains only the common lexical ancestors. This also
                # handles entry into a nested case or a label inside a loop.
                if active != ins.scopes:
                    common = 0
                    for old, new in zip(active, ins.scopes):
                        if old is not new: break
                        common += 1
                    while len(env) > common + 1: self.leave_scope(env)
                    active = ins.scopes
                    env.extend({} for _ in range(len(active) - common))
                pc += 1
                if ins.op == 'jump': pc = ins.targets[None]
                elif ins.op == 'branch':
                    if not self.require_bool(self.eval(ins.expr, env)): pc = ins.targets[None]
                elif ins.op == 'switch':
                    key = self.eval(ins.expr, env)
                    pc = ins.targets.get(key, ins.targets[None])
                elif ins.op == 'decl':
                    var, ty = ins.value
                    if ty.name == "Array" or ty.name in self.structs:
                        self.allocate(_type_storage_units(ty, self.structs))
                    value = self.eval(ins.expr, env)
                    self.check_value(ty, value)
                    if var in env[-1]: env[-1][var].value = value
                    else: env[-1][var] = Cell(value)
                elif ins.op == 'expr': self.eval(ins.expr, env)
                elif ins.op == 'return':
                    value = None if ins.expr is None else self.eval(ins.expr, env)
                    self.check_value(rt, value)
                    return value
        finally:
            while len(env) > 1: self.leave_scope(env)
        if rt.name != "void": raise AgError(f"function {name} did not return a value")

    def local(self, e, env):
        # A jump can bypass an initializer. Materialize zero storage on first
        # use, without accidentally reading a shadowed outer declaration.
        depth, ty = e.binding
        scope = env[depth]
        if e.value not in scope: scope[e.value] = Cell(self.zero_value(ty))
        return scope[e.value]

    def eval(self,e,env):
        try:
            return self.eval_inner(e,env)
        except AgError as exc:
            if str(exc).startswith("line "): raise
            raise AgError(f"line {e.line}: {exc}") from None
    def eval_inner(self,e,env):
        if e.op == "literal": return e.value
        if e.op == "string": return self.literal_location(e.value).cell.value
        if e.op == "char_init":
            data, length = e.value
            return list(data[:length]) + [0] * max(0, length - len(data))
        if e.op == "zero": return self.zero_value(e.value)
        if e.op in ("convert", "cast"):
            return convert_value(self.eval(e.children[0], env), e.value.name)
        if e.op == "name": return self.local(e, env).value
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
            self.allocate(_type_storage_units(e.value, self.structs))
            value = self.zero_value(e.value)
            return Location(self.vm._memory.create(value, "aglang", storage_units(value)))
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
                    dest = dest[index]
                dest[path[-1]] = self.eval(item, env)
            return values
        if e.op == "compound_literal":
            if e.value.name == "Array": return self.load(self.location(e, env))
            return self.eval(e.children[0], env)
        if e.op == "struct_init":
            if e.value not in self.structs: raise AgError(f"unknown structure {e.value}")
            vals={k:self.eval(v,env) for k,v in e.children}
            fields=self.structs[e.value]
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
            return integer_unary(e.value, v, e.precision)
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
            if op in INTEGER_OPS: return arithmetic(op, a, b, e.precision)
            return COMPARISONS[op](a, b)
        raise AgError(f"unsupported expression {e.op}")
    @staticmethod
    def require_bool(v):
        if not isinstance(v,bool): raise AgError("condition must be bool")
        return v
    def location(self, e, env):
        if e.op == "string": return self.literal_location(e.value)
        if e.op == "compound_literal" and e.value.name == "Array":
            value = self.eval(e.children[0], env)
            # One object per literal site in each active block invocation.
            cell = env[-1].setdefault(id(e), Cell(value))
            cell.value = value
            return Location(cell)
        if e.op == "name": return Location(self.local(e, env))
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
                items = parent.copy(); items[key] = value; value = items
            else:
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
                old = convert_value(old, e.precision)
                value = arithmetic(op, old, rhs, e.precision)
                value = convert_value(value, e.numeric_target)
        self.store(location, value)
        return old if e.op == "postfix" else value

    def check_value(self,ty,v):
        if ty.name in REAL and type(v) is not float: raise AgError(f"expected {ty}")
        if ty.name == "bool":
            if type(v) is not bool: raise AgError("expected bool")
        elif ty.name in INTEGRAL:
            if type(v) is not int: raise AgError(f"expected {ty}")
            checked(v, ty.name)
        if ty.name == "void" and v is not None: raise AgError("expected void")
        if ty.name == "Pointer" and v is not None and not isinstance(v, Location): raise AgError(f"expected {ty}")
        if ty.name=="Array":
            if not isinstance(v,list) or len(v) != ty.length: raise AgError(f"expected {ty}")
            for x in v:
                self.check_value(ty.element,x)
        if ty.name in self.structs:
            if not (isinstance(v,tuple) and len(v)==2 and v[0]==ty.name and isinstance(v[1],dict)):
                raise AgError(f"expected {ty}")
            if set(v[1]) != set(self.structs[ty.name]): raise AgError(f"invalid fields for {ty}")
            for field, field_type in self.structs[ty.name].items():
                self.check_value(field_type,v[1][field])
    def host_value(self, ty, value):
        if ty.name == "Pointer" and value is not None:
            value.remaining()
            return AgRef._create(self.vm, value, ty.element)
        if isinstance(value, tuple):
            return {key: self.host_value(self.structs[ty.name][key], item) for key, item in value[1].items()}
        if isinstance(value, list):
            return [self.host_value(ty.element, item) for item in value]
        return value
    def language_value(self, ty, value, path):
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
            return (ty.name, {key: self.language_value(field, value[key], f"{path}.{key}")
                              for key, field in fields.items()})
        if ty.name == "Array" and type(value) is list:
            if len(value) != ty.length: raise AgError(f"{path}: expected {ty}")
            return [self.language_value(ty.element, item, f"{path}[{i}]") for i, item in enumerate(value)]
        if ty.name in REAL and type(value) in (int, float): return real_value(value, ty.name)
        if ty.name == "void" and value is None: return None
        if ty.name == "bool" and type(value) is bool: return value
        if ty.name in INTEGRAL and ty.name != "bool" and type(value) is int:
            try: return checked(value, ty.name)
            except AgError as exc: raise AgError(f"{path}: {exc}") from None
        raise AgError(f"{path}: expected {ty}")
