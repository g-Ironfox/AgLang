"""Lower structured statements and labels to a shared, scope-aware control graph."""
from dataclasses import dataclass, field

from .ast import Expr
from .errors import AgError


@dataclass
class Instruction:
    op: str
    line: int
    scopes: tuple
    expr: Expr | None = None
    value: object = None
    targets: dict = field(default_factory=dict)


class Flow:
    def __init__(self, body):
        self.code = []
        self.labels = {}
        self.gotos = []
        self.scopes = ()
        self.breaks = self.continues = self.switch = None
        for child in body.children: self.lower(child)
        for jump, name in self.gotos:
            if name not in self.labels: raise AgError(f"line {jump.line}: undefined label {name}")
            jump.targets[None] = self.labels[name]

    def emit(self, op, stmt, expr=None, value=None):
        ins = Instruction(op, stmt.line, self.scopes, expr, value)
        self.code.append(ins)
        return ins

    def scoped(self, stmt):
        self.scopes += (object(),)
        self.lower(stmt)
        self.scopes = self.scopes[:-1]

    def patch(self, jumps):
        for jump in jumps: jump.targets[None] = len(self.code)

    def lower(self, s):
        op = s.op
        if op == 'block':
            self.scopes += (object(),)
            for child in s.children: self.lower(child)
            self.scopes = self.scopes[:-1]
        elif op == 'decls':
            for child in s.children: self.lower(child)
        elif op in ('decl', 'return', 'expr'):
            self.emit(op, s, s.children[0], s.value)
        elif op == 'goto':
            self.gotos.append((self.emit('jump', s), s.value))
        elif op in ('label', 'case'):
            labels = self.labels if op == 'label' else self.switch.targets
            if s.value in labels: raise AgError(f"line {s.line}: duplicate {op} {s.value}")
            labels[s.value] = len(self.code)
            self.emit('label', s)
            self.lower(s.children[0])
        elif op == 'if':
            cond, yes, no = s.children
            branch = self.emit('branch', s, cond)
            self.scoped(yes)
            if no is not None:
                end = self.emit('jump', s)
                self.patch([branch]); self.scoped(no); self.patch([end])
            else: self.patch([branch])
        elif op == 'switch':
            outer = self.switch, self.breaks
            self.switch, self.breaks = self.emit('switch', s, s.children[0]), []
            self.scoped(s.children[1])
            self.switch.targets.setdefault(None, len(self.code))
            self.patch(self.breaks)
            self.switch, self.breaks = outer
        elif op in ('while', 'for', 'do'):
            outer = self.breaks, self.continues
            self.breaks, self.continues = [], []
            if op == 'for':
                init, cond, post, body = s.children
                self.scopes += (object(),)
                if init: self.lower(init)
                test = cond
            elif op == 'do':
                cond, body = s.children
                post = None
                test = None
            else:
                cond, body = s.children
                post = None
                test = cond
            start = len(self.code)
            if test is not None: self.breaks.append(self.emit('branch', s, test))
            self.scoped(body)
            self.patch(self.continues)
            if post: self.lower(post)
            if op == 'do': self.breaks.append(self.emit('branch', s, cond))
            self.emit('jump', s).targets[None] = start
            self.patch(self.breaks)
            if op == 'for': self.scopes = self.scopes[:-1]
            self.breaks, self.continues = outer
        elif op in ('break', 'continue'):
            jumps = self.breaks if op == 'break' else self.continues
            jumps.append(self.emit('jump', s))
        elif op not in ('empty', 'complete'):
            raise AgError(f"unsupported statement {op}")

    def falls_through(self, fold=None):
        pending, seen = [0], set()
        while pending:
            pc = pending.pop()
            if pc == len(self.code): return True
            if pc in seen: continue
            seen.add(pc)
            ins = self.code[pc]
            pending.extend(ins.targets.values())
            if ins.op not in ('jump', 'switch', 'return'): pending.append(pc + 1)
        return False
