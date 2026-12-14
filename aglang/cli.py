"""Command-line runner."""
from __future__ import annotations

import argparse
import json
import sys

from .compiler import run
from .errors import AgError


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
