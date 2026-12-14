"""AgLang types, qualification and write permissions."""
from __future__ import annotations

import builtins
from dataclasses import dataclass, replace

from .ast import Expr
from .errors import AgError
from .numeric import ALIASES, SIGNED, UNSIGNED


@dataclass(frozen=True)
class AgType:
    name: str
    element: AgType | None = None
    length: builtins.int | Expr | None = None
    const: builtins.bool = False

    def __post_init__(self):
        if self.name in ALIASES: object.__setattr__(self, "name", ALIASES[self.name])

    @classmethod
    def integer(cls, bits: builtins.int, *, signed=True, const=False) -> AgType:
        """Construct a fixed-width integer; int64_t is long on AgLang LP64."""
        widths = (8, 16, 32, 64)
        if type(bits) is not int or bits not in widths or type(signed) is not bool:
            raise AgError("expected 8, 16, 32 or 64 bits and a boolean signed flag")
        return cls((SIGNED if signed else UNSIGNED)[widths.index(bits)], const=const)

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
        from .parser import Parser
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
        # Reuse the compiler grammar without importing it during type definition.
        from .checker import Checker
        from .parser import Parser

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
