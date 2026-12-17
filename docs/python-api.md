# Embedding AgLang in Python

Run the examples from the repository root with Python 3.10 or later. The core
interpreter and [Arena helper](../aglang/arena.py) use the standard library.
See the [language guide](language-design.md) for AgLang syntax.
For the host-driven workflow and Agent event example, see the
[embedding workflow guide (Chinese)](embedding-workflow.md).

## Choose an entry point

| Python API | AgLang entry | Lifetime |
| --- | --- | --- |
| `aglang.run(source, modules=...)` | `int main()` with no arguments | Compile and execute once in a temporary VM |
| `program.function(name)` | Named source function with a pointer-free signature | Reuse checked code with a fresh VM per call |
| `vm.function(name)` | Named source function, including pointer parameters and results | Reuse checked code and allocations until the host closes the VM |

`aglang.compile(source, modules=...)` checks the whole source and returns an
`AgProgram`. Embedded scripts may omit `main`. Both binding methods accept
optional `params` and `returns` keywords to verify the exact signature before
execution. Call the resulting Python function with positional arguments.

```python
import aglang

program = aglang.compile("int square(int n) { return n * n; }")
integer = aglang.AgType.int()
square = program.function("square", params=(integer,), returns=integer)
assert square(6) == 36
```

A value-only entry can use pointers internally and call typed Python callbacks.
`program.function()` checks the entire public signature, including fields and
array elements. For example, a structure with an `int *` field requires an
explicit VM even when a particular instance contains `NULL`.

## Virtual headers

Publish structure layouts in `HostModule.structs` and typed callbacks in
`HostModule.functions`. A single include exposes both: AgLang can use a host
structure as a parameter and pass it to a Python callback without redeclaring
it. By-value structures cross the boundary as dictionaries in both directions.

Register `modules={"tools": tools}` in Python and write `#include <tools.h>`
on its own line in AgLang, without a trailing semicolon. The `.h` suffix is
only part of the AgLang directive. Repeated includes are ignored. No physical
file is needed. Each program can only include modules registered by its host.

### AgLang source libraries

Both `compile` and `run` accept `libraries`, a mapping from bare names to
AgLang source strings. Use double quotes for these headers and angle brackets
for Python `HostModule` declarations. Neither form reads files from disk.

```python
import aglang

program = aglang.compile('''
    #include "math.h"
    int decide(int n) { return twice(n); }
''', libraries={"math": "int twice(int x) { return x * 2; }"})
assert program.function("decide")(21) == 42
```

Only included libraries are compiled. They can declare structures and functions
but cannot define `main`. Nested includes share one namespace and VM. Each
library loads once; cycles and duplicate declarations fail compilation. The
1,000,000-character limit covers the root and all included libraries together.

## Share a buffer in both directions

The host registers `normalize` and passes its module to `compile`. The script
includes `<tools.h>` and calls the Python function with a pointer. Python edits
the buffer in place. AgLang then reads the updated scores and increments the
persistent total. The final call passes an empty input with count zero.

```python
from aglang import AgRef, HostFunction, HostModule, AgType, compile
from aglang.arena import Arena


def normalize(scores: AgRef | None, count: int) -> None:
    for i in range(count):
        scores[i] = max(0, scores[i])


integer = AgType.int()
ptr = AgType.pointer(integer)
tools = HostModule(structs={}, functions={
    "normalize": HostFunction((ptr, integer), AgType.void(), normalize),
})
program = compile('''
    #include <tools.h>
    void update(int *total, int *scores, int count) {
        normalize(scores, count);
        for (int i = 0; i < count; i++) {
            *total += scores[i];
        }
    }
''', modules={"tools": tools})

with program.create_vm() as vm:
    update = vm.function("update", params=(ptr, ptr, integer), returns=AgType.void())
    total = vm.alloc("int")
    for values in ([10, -4, 5], [27, -1], []):
        with Arena(vm) as frame:
            scores = frame.array("int", values) if values else None
            update(total, scores, len(values))
            if scores is not None:
                assert list(scores) == [max(0, x) for x in values]
        assert scores is None or not scores.valid
    assert total.read() == 42
assert not total.valid
```

`HostFunction` requires an explicit tuple of parameter types, a return type,
and a callable. Python annotations alone do not register a signature.
`HostModule.structs` maps structure names to ordered field declarations, e.g.
`{"Observation": {"position": AgType.int()}}`. Declare referenced structures
before using them in host fields. Register only the modules a script needs.

## Building signatures

High-level calls through `AgProgram.function()` and `aglang.run()` prefer the C runtime. If C cannot build or translate the checked program, they use the Python runtime. Errors after C execution begins are returned as-is and are not retried. `AgProgram.create_vm()` and `AgVM` explicitly select the Python backend; `AgCVM` explicitly selects C.

`AgProgram.create_vm()` returns an `AgVM`. Use `AgType` objects for
`HostFunction` declarations and exact `params` and `returns` checks.
`AgType.parse()` accepts one type without a variable name or semicolon.

```python
from aglang import AgType

row_pointer = AgType.parse("const int (*)[4]")
assert row_pointer == AgType.pointer(AgType.array(AgType.int(const=True), 4))
assert AgType.parse("int *const") == AgType.pointer(AgType.int(), const=True)
assert AgType.parse("const Observation *") == AgType.pointer(
    AgType.struct("Observation", const=True)
)
```

Structure names are symbolic until checked against a specific program.
Array lengths must be fixed. For an AgLang parameter `int rows[][4]`,
use the adjusted pointer type `AgType.parse("int (*)[4]")`. Function
pointers and `void *` are unsupported. `vm.alloc` and `vm.array` also
accept these type strings directly, as in `vm.alloc("int[4]", 3)` for
three rows of four integers.

## Type mapping

The fixed LP64 model uses 32-bit `int`. For previous 64-bit `int` interfaces,
change both sides to `long` or `int64_t`. `AgType.integer(64)` denotes `long`,
not `long long`. `AgType.integer(16, signed=False)` is `uint16_t`.
`AgType.parse("const unsigned long long *")` preserves the exact C rank.
Python integers must fit the target range at all VM and callback boundaries;
only AgLang's own unsigned operations and conversions wrap. The LP64 aliases
`intptr_t`, `uintptr_t`, `intmax_t` and `uintmax_t` map to signed or unsigned
`long`. `_Bool` aliases `bool`.

| AgLang | Python declaration | Python value |
| --- | --- | --- |
| `int` | `AgType.int()` | Signed 32-bit `int`, excluding `bool` |
| `float` | `AgType.float()` | Finite Python float rounded to binary32 |
| `double` | `AgType.double()` | Finite Python float (binary64) |
| `bool` | `AgType.bool()` | `bool` |
| `char` | `AgType.char()` | Python integer from 0 to 255 |
| `char *` | `AgType.parse("char *")` | `AgRef` to bytes, or `None` |
| `State` | `AgType.struct("State")` | `dict` with exactly the declared fields |
| `int items[3]` inside a structure | `AgType.array(AgType.int(), 3)` | A copied `list` of exactly three integers |
| `int *` | `AgType.parse("int *")` | Live `AgRef` to `int` in this VM, or `None` for `NULL` |
| `const int *` | `AgType.parse("const int *")` | Read-only `AgRef` or `None` |
| `int *const` | `AgType.parse("int *const")` | Fixed pointer binding with a writable target |
| `void` | `AgType.void()` | `None` as a result |

For exact signature checks, place `const=True` at the declared level. For
`const int rows[][3]`, the pointed-to row is `AgType.parse("const int[3]")`.
A writable reference can be passed to a read-only parameter. A read-only
reference cannot be passed or returned as a writable pointer. This applies in
both directions, including callbacks and pointer fields.

Read-only views reject `write`, item assignment and `write_cstr`. `offset`
and `field` preserve the restriction. Other writable aliases remain usable.
For a pointer field in a read-only structure, the stored pointer cannot be
replaced, but the pointee follows the field's own declared type.

The same mapping applies to parameters and results in either direction.
Array parameters such as `int items[]` and `int items[3]` use the `int *`
signature. Register a pointer, bind with `vm.function`, and pass an `AgRef`
plus an explicit length. For `int rows[][3]` or `int (*rows)[3]`, use `AgType.pointer(row)`
where `row = AgType.array(AgType.int(), 3)`. Create the buffer with
`vm.array(row, [[1, 2, 3], [4, 5, 6]])`. Functions can return a structure
containing an array. Direct array returns are rejected.

An `AgRef` borrowed from an array compound literal expires when its AgLang
block exits. For a live array of length `N`, `&a[N]` can cross the boundary
as a reference with `len(ref) == 0`. Reading or writing through it raises
`AgError`.

Structures and embedded arrays are copied recursively. Pointer fields retain their
identity and lifetime. A Python integer cannot serve as an address.

## Allocate and access storage

- `vm.alloc(ty, count=1)` initializes a positive number of elements. Initial
  values are zero, `False`, a zero byte, a recursively initialized array, `NULL`, or a structure
  whose fields follow these rules.
- `vm.array(ty, values)` copies a nonempty Python list into VM storage. Later
  changes to the buffer leave the original Python list unchanged. Both methods
  accept a type name or an `AgType` object.
- `ref.read()` returns a value snapshot. `ref.write(value)` replaces it after
  checking the type. `ref.field(name)` gives a live reference to a field.
- `ref[i]` reads an element and `ref[i] = value` writes it. `ref.offset(i)`
  gives a reference starting at that element. Indices are nonnegative and
  strictly less than `len(ref)`, the remaining number of accessible elements.
  A field reference has length one. `ref.type` gives the target `AgType`.
- `ref.valid` reports whether the target is still live. Other references stored
  inside it can expire independently. Release storage only at its base.

```python
import aglang

program = aglang.compile('''
    struct Item { int score; }
    struct Input { Item *items; int count; }
    int *last(Input *obs) {
        if (obs->count == 0) { return NULL; }
        return &obs->items[obs->count - 1].score;
    }
''')
with program.create_vm() as vm:
    obs = vm.alloc("Input")
    last = vm.function("last")
    assert last(obs) is None
    items = vm.array("Item", [{"score": 10}, {"score": 20}])
    obs.write({"items": items, "count": len(items)})
    score = last(obs)
    score.write(42)
    assert items[1] == {"score": 42}
    assert score == items.offset(1).field("score")
    obs.write({"items": None, "count": 0})
    vm.free(items)
    assert not score.valid
```

## UTF-8 buffers

`read_cstr()` decodes the bytes up to the first NUL. `write_cstr(text)` returns
the UTF-8 byte count and writes a trailing zero. It rejects embedded NUL and
checks capacity before writing. Allocate room for the terminator. A callback
can use the same helpers on a borrowed `char *`. Use integer indexing for
binary data, including arbitrary bytes and embedded zeros.

```python
import aglang

program = aglang.compile("int length(char *s) { return strlen(s); }")
with program.create_vm() as vm:
    buf = vm.alloc("char", 7)
    assert buf.write_cstr("你好") == 6
    assert vm.function("length")(buf) == 6
    assert buf.read_cstr() == "你好"
```

## Ownership and errors

| Created by | Released by |
| --- | --- |
| AgLang local declaration | Scope exit, including early return |
| AgLang `alloc(T)` | AgLang `free(p)` or VM shutdown |
| Python `vm.alloc` or `vm.array` | `vm.free(ref)` or VM shutdown |
| `Arena(vm)` helper | `arena.close()` or context exit frees remaining Python allocations. Early `vm.free` is allowed. |

Passing a pointer to another function preserves ownership. To release an
AgLang heap object from Python before VM shutdown, call an AgLang function
that frees it. A callback borrowing a local address must finish using it
before the local scope ends. Closing a VM invalidates all its references.

The VM supports sequential calls. A callback may read or write references
while the VM executes. Re-entering the same VM or closing it during a call
raises `AgError`. Each invocation resets its work budget. The default live
storage limit is 8,000,000 logical units, configurable with
`program.create_vm(memory_limit=...)`. A stored value costs one unit plus
its recursively stored contents. A pointer costs one unit.

Catch `aglang.AgError` for language, binding, invalid reference, and budget
errors. Failed calls can leave earlier writes and external effects visible.
Use a context manager for deterministic cleanup. Host callbacks are trusted
Python code and require their own timeouts and isolation policies.

For complete applications, see the [engine](../examples/engine/engine_demo.py),
[shared memory](../examples/memory/demo.py), and [LLM host](../examples/llm/aglang_llm.py).
