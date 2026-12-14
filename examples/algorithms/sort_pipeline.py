"""Read a JSON integer array, sort it in AgLang, and emit a JSON array."""
import json
from pathlib import Path
import sys

from aglang import AgError, AgType, compile


def main() -> int:
    try:
        values = json.load(sys.stdin)
        if not isinstance(values, list):
            raise AgError("expected a JSON array of int values")

        source = Path(__file__).with_name("insertion_sort.ag").read_text(encoding="utf-8")
        program = compile(source)
        integer = AgType.int()
        with program.create_vm() as vm:
            sort = vm.function("insertion_sort", params=(AgType.pointer(integer), integer),
                               returns=AgType.void())
            if values:
                buffer = vm.array(integer, values)
                sort(buffer, len(values))
                values = list(buffer)
        json.dump(values, sys.stdout)
        sys.stdout.write("\n")
    except (AgError, ValueError, OSError, RecursionError) as exc:
        print(f"sort pipeline: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
