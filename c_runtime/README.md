# Native C runtime

The optional native runtime is available as a Python SDK. `aglang_c_runtime.c` is a small
C stack VM. `aglang_c.py` reuses the `aglang` lexer, parser and type checker, translates
checked functions into bytecode, then invokes the native engine via `ctypes`.
The Python execution backend lives alongside this package in `python_runtime/`.

```python
from c_runtime import run

source = """
int sum(int n) {
    int total = 0;
    for (int i = 0; i <= n; i++) total += i;
    return total;
}
int main() { return sum(9); }
"""
assert run(source) == 45
assert run("int square(int n) { return n*n; }", "square", (7,)) == 49
```

The current subset supports functions with `bool`, `float`, `double`, signed or unsigned integer parameters
from 8 to 64 bits, and internal scalar/pointer and structure parameters and
returns. Structure values are flattened into bounded VM slots for function calls;
array parameters use the language's pointer adjustment. Functions can return `void`,
`bool`, either real type, or any supported integer type (`char`, `signed char`, `unsigned char`,
`short`, `unsigned short`, `int`, `unsigned int`, `long`, `unsigned long`,
`long long`, and `unsigned long long`), function calls (including recursion),
scalar locals, local structures with scalar, pointer, nested-structure, and fixed-size array fields, fixed-size local arrays of supported scalar or structure types, structure copies and C-style compound-literal assignment, local array decay, pointer indexing and arithmetic, addresses of local scalar/array/structure fields, scalar and field dereference, and `alloc`/`free`,
nested lexical scopes, integer and floating arithmetic, comparisons, short-circuit
boolean operators, unary minus, logical not and bitwise complement, assignment and
compound assignment,
`++`/`--`, conditional expressions, `if`/`else`, `while`, `do` and `for`
loops, plus `switch`/`case`/`default` with C-style fallthrough, `break`,
`continue`, and `goto`. The VM has a shared instruction budget, bounded operand
and local stacks, and a 64-level call limit. Unsupported source features are
rejected explicitly; execution never silently falls back to Python.

At the Python `run` boundary, pointer parameters to scalar buffers accept `None`, lists, or tuples. Lists are copied back after execution, including writes performed before a runtime error; tuple inputs are copied in and remain unchanged. Pointer returns and structure values at the `run` boundary, as well as host callbacks with pointer or aggregate signatures, remain out of scope. Internal whole-structure pointer loads and structure assignments used as expressions are supported, including as call arguments and return values. Signed integer
conversions are range checked to match the current Python runtime. Floating-to-integer
conversion truncates toward zero; unsigned results wrap to the target width. Floating
values use IEEE-754 single or double precision.
Pointers share bounded region handles inside one C execution. Local and heap region lifetimes are tracked, including scope exit, heap release, and array one-past bounds. Whole aggregate values can be copied to and from pointers; aggregate assignment expressions produce the assigned structure value. Both execution backends use the checked function instruction stream as the resource-metering source: each checked statement/branch instruction consumes one unit of execution fuel, up to 1,000,000 per top-level call. Aggregate initialization and explicit heap allocation charge allocation work separately, up to 1,000,000 units per operation and 8,000,000 per top-level call. Persistent VM memory is measured in flattened typed storage slots (array elements and recursively expanded structure fields); the default limit is 8,000,000 slots and released allocations return their slots. The shared limits also include 1,000,000 local slots and 64 nested calls. Python and C use these same limits and report the same resource-limit category.

A GCC-compatible compiler named by `CC` (or `gcc` by default) is required.
The bridge builds the shared library on first use, caches it in the system
temporary directory using the source and compiler flags as its cache key, and
loads it through `ctypes`. Install the Python package with `python -m pip install .`.


## Persistent C VM SDK

`AgCVM` exposes a persistent C runtime from Python. Its boundary supports scalar and structure values, references to scalar, structure, and fixed-size array storage, with bounded field views preserved when passed across the Python boundary, plus scalar-signature host callbacks:

```python
from c_runtime import AgCVM

with AgCVM("int *next(int *p) { *p += 1; return p; }") as vm:
    value = vm.alloc("int")
    value.write(40)
    returned = vm.function("next")(value)
    assert returned.read() == 41
```

The VM owns its heap across calls. `alloc`, `array`, `free`, `AgCRef.read`/`write`, field views, indexed array references, iteration, C string helpers, aggregate arguments and returns, and pointer returns share that memory until `close`. `AgCVM` also accepts an already checked `AgProgram`, and `function()` accepts optional exact `params` and `returns` checks. Host callbacks also accept scalar, pointer, and structure signatures; callback pointers are `AgCRef` objects from the same VM. Exact parity with `AgVM` remains unfinished. High-level calls through `aglang.run()` and `AgProgram.function()` try the C backend first and fall back to Python when C cannot build or translate the checked program. Runtime errors after C execution begins are returned directly and never retried. Explicit `AgVM` and `AgCVM` instances select a backend directly.
