"""Tokenization and virtual header directives."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import AgError
from .numeric import ASSIGNMENTS


@dataclass
class Token:
    kind: str
    value: str | bytes
    line: int
    col: int


KEYWORDS = {"goto", "typedef", "enum", "switch", "case", "default", "do"}
NUMBER = re.compile(
    r"(?P<real>(?:0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)[pP][+-]?[0-9]+|(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)[fF]?)"
    r"|(?P<int>(?:0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*)"
)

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
            kind = number.lastgroup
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
