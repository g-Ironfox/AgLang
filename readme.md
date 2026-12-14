# AGLang

AgLang is a sandboxed language for agents in virtual environments, designed to make decision operators easy to write, execute, and evolve.

AgLang aims to reduce the complexity of agent decision logic, making agent evolution more trustworthy:

- **No complex, agent-managed development toolchain**: agents work within a platform-provided, stable execution environment instead of installing compilers, switching language versions, or managing dependencies and configuration. This avoids toolchain conflicts caused by agents changing their environment, and prevents code rollback from restoring a version that no longer matches that environment.
- **Lightweight execution**: a small runtime keeps startup, deployment, and execution overhead low.
- **Controlled execution**: explicit capabilities and resource limits constrain how decision logic interacts with its environment.
- **Simple environment integration**: a consistent interface connects decision logic to virtual environments for testing and execution.
- **Low-cost recovery and rollback**: a small, simple execution environment limits the dependencies, configuration, and runtime state that must be tracked and restored. Versioned decision logic can be replaced or reverted together with its stable execution context, without reconstructing a complex development environment.
- **Friendly for LLM**: Familiar C-style syntax with a small, explicit, statically checked language surface.

## Documentation

- [中文说明](docs/readme/chinese.md)
- [Python embedding guide](docs/python-api.md) covers function binding, typed callbacks, VM lifetimes, `AgRef`, and `Arena`.

Read the [AgLang User Guide](docs/language-design.md) for syntax, types, functions, structures, arrays, and execution rules.

## Python interpreter

Requires Python 3.10 or later; the core interpreter has no third-party dependencies.
Save a UTF-8 program with the `.ag` extension and define `int main()`:

```c
int main() {
    return 6 * 7;
}
```

```powershell
python -m aglang examples/basics/energy.ag
```

The included example prints `70`. The interpreter checks the entire program
before execution and prints only the JSON value returned by `main()` to stdout.
A successful run exits with status 0 (not the AgLang return value); language
and file errors go to stderr and exit with status 1. Invalid command-line
arguments exit with status 2.

The implementation supports C-style declarations, arrays, structures, functions,
`typedef`, enums, function prototypes, `float` and `double`, numeric casts,
lexical scopes, `if`/`while`/`for`/`do`/`switch`, `break`/`continue`, assignment expressions,
prefix and postfix updates, `?:`, comma expressions, bitwise operators,
typed pointers, LP64 integers with checked signed arithmetic, `sizeof`, `strlen`, and `strcmp`. External host
capabilities require explicit module registration and a matching `#include`. The Python API is `aglang.run(source, modules=...)`, returning an
entry value or raising `aglang.AgError`; `modules` is optional and keyword-only.

Python hosts use `AgProgram`, `AgVM`, and `AgType`. Build a signature with
`AgType.parse("const Observation *")` or compose it from constructors such as
`AgType.pointer(AgType.struct("Observation", const=True))`. See the
[signature examples](docs/python-api.md#building-signatures).

### Interpreter layout

`python -m aglang` and `python aglang.py` use the same CLI. The public Python
API remains available from `aglang`. Inside the package:

- `compiler.py` coordinates `lexer.py`, `parser.py` and `checker.py` and exposes `AgProgram`.
- `ast.py`, `types.py` and `numeric.py` define syntax nodes, types and shared arithmetic rules.
- `interpreter.py` executes checked code. `vm.py` owns `AgVM` and `AgRef`; `memory.py` tracks storage and lifetimes.
- `host.py` defines Python callback signatures. `arena.py` provides optional scoped cleanup.

### Type qualifiers

Parameters are mutable local copies by default. `const int *p` lets a function
advance `p` while reading elements. `int *const p` fixes the pointer while
allowing writes to its target. `const int *const p` restricts both. Python
callbacks receive a read-only `AgRef` for a pointer to a `const` object.

### Text

`char` holds one unsigned byte. `char name[] = "agent"` creates a writable
array. `const char *name = "agent"` points to a read-only literal. Use `strlen`
for the length in bytes and `strcmp(a, b) == 0` for equal contents. Python
callbacks use [UTF-8 buffers](docs/python-api.md#utf-8-buffers) via `AgRef`.

### Arrays

Use `int a[4]` for zero-initialized storage, `int a[] = {1, 2, 3}` for an
inferred length, and `int m[2][3]` for a matrix. Compute the element count
with `sizeof(a) / sizeof(a[0])` before passing `a` to a function. Array
parameters decay to pointers. `int (*p)[3] = m` points to the first row.
Bounds accept constant arithmetic and `sizeof`. Use `int m[][2] = {1, 2, 3, 4}`
for row-major initialization, `int a[] = {[5] = 42}` for sparse initialization,
and `(int[]){1, 2}` for a writable array with block lifetime.
The [LLM example](examples/llm/llm.ag) passes
a message buffer and its count to Python. See [array semantics](docs/language-design.md#arrays)
for bounds, pointer arithmetic, and the VM's logical sizes.

### Embedding in Python

The entry point is deliberately fixed at `int main()` with no parameters. It
returns the integer result of one execution step. Environment state and actions
are supplied through explicitly registered host modules and injected functions;
the host owns scheduling and persists state between steps. Structures and arrays
remain available to ordinary functions and typed host calls, but do not cross
the `main` boundary. The LLM example host follows the same entry contract.

An embedded script can omit `main`. Compile it once, bind a source function,
and call it from Python whenever the application needs a decision:

```python
import aglang

integer = aglang.AgType.int()
engine = aglang.HostModule({}, {
    "nearest_target": aglang.HostFunction((), integer, lambda: 42),
})
program = aglang.compile('''
    #include <engine.h>
    struct Observation { int hp; }
    struct Decision { int target; bool retreat; }
    Decision decide(Observation obs) {
        return (Decision){ .target = nearest_target(), .retreat = obs.hp < 20 };
    }
''', modules={"engine": engine})
decide = program.function("decide", params=(aglang.AgType.struct("Observation"),),
                          returns=aglang.AgType.struct("Decision"))
assert decide({"hp": 18}) == {"target": 42, "retreat": True}
assert decide({"hp": 35}) == {"target": 42, "retreat": False}
```

Binding can check the exact declared parameter and return types. Every Python
call starts a fresh execution budget. Both directions use dictionaries for
structures, lists for fixed array fields, and `None` for `void` results. Fields and types
must match exactly, and nested aggregates are copied rather than shared.

### Sharing memory with Python

Use `program.create_vm()` to keep allocations alive across calls. Run
`python -m examples.memory.demo` for a [two-frame example](examples/memory/demo.py)
where [AgLang](examples/memory/scores.ag) calls Python to edit a shared buffer.

```python
import aglang

program = aglang.compile("void increment(int *p) { (*p)++; }")
with program.create_vm() as vm:
    increment = vm.function("increment")
    value = vm.alloc("int")
    value.write(41)
    increment(value)
    assert value.read() == 42
assert not value.valid
```

- `vm.alloc(T, count=1)` zero-initializes storage. `vm.array(T, values)` copies
  a nonempty Python list into a new buffer. Use `None` and count zero for empty
  input. `T` accepts a type name or `AgType` object.
- `AgRef` supports `read()`, `write(value)`, `ref[i]`, `ref[i] = value`,
  `len(ref)`, `offset(i)`, `field(name)`, `type`, and `valid`. Reads of
  structures and arrays produce copies. Pointer fields remain references.
- `vm.free(ref)` releases a Python allocation at its base. For scoped cleanup,
  import `Arena` with `from aglang.arena import Arena` and use `with Arena(vm) as frame`.
  On exit, the helper frees any `frame.alloc` and `frame.array` allocations still
  live, including when an exception occurs. You can free them early with `vm.free`. AgLang `free`
  releases only AgLang `alloc` objects. Closing the VM invalidates every reference.
- Use `AgType.parse("int *")` to declare an `int *` host parameter or
  return value. Both directions accept a live, correctly typed `AgRef` from the
  current VM or `None` for `NULL`. A callback can borrow a local address only
  while its scope is alive.
- `program.function()` still requires a pointer-free public signature. It and
  `run()` use a temporary VM per call. An explicit VM supports sequential calls,
  resets execution work per call, and retains writes even if a call fails.
  `create_vm(memory_limit=8_000_000)` limits live heap and host storage in
  logical units. Each value costs one unit plus its contents or UTF-8 bytes.

This reference implementation limits source size to 1,000,000 characters, call
depth to 64, execution work to 1,000,000 units, individual aggregate allocation
to 1,000,000 units, and cumulative aggregate allocation to 8,000,000 units.
String allocation units are UTF-8 bytes; array/structure units are element/field
slots. These are conservative logical budgets, not an operating-system memory
quota or a process-isolation boundary. Deep syntax/value nesting may also reach
Python's recursion limit and is reported as a resource error. Run untrusted
input in an independently isolated process when hard isolation is required.

### AgLang calling Python: the DeepSeek example

External capabilities are explicitly supplied by the Python host, not available
to AgLang source by default. In `examples/llm/`, `aglang_llm.py` explicitly registers
the Python function `llm_chat` and its types (`LLMConfig` and `LLMMessage`).
`llm.ag` includes `<llm.h>` and calls that Python function.
It uses the OpenAI-compatible, non-streaming Chat Completions endpoint via
`requests`. Install its separate dependency with
`python -m pip install -r examples/llm/requirements-llm.txt`.

The host supplies the API key and decides whether to grant the capability:

From the repository root, run the example host (PowerShell):

```powershell
$env:DEEPSEEK_API_KEY = "your-api-key"
python -m examples.llm.aglang_llm examples/llm/llm.ag
```

This entry point registers `llm` explicitly. Running the same example with
`python -m aglang examples/llm/llm.ag` does not register it and reports
`unknown host module llm`. Use `--base-url` on the LLM entry point to select
another OpenAI-compatible endpoint. The key is read from the environment,
not a command-line argument. Ordinary programs still use `python -m aglang`.

For Python embedding, register the module explicitly:

```python
import os

from aglang import run
from examples.llm.aglang_llm import create_llm_module

with open("examples/llm/llm.ag", encoding="utf-8") as source:
    result = run(source.read(), modules={
        "llm": create_llm_module(os.environ["DEEPSEEK_API_KEY"]),
    })
print(result)  # Number of UTF-8 bytes in the returned text.
```

The example uses `deepseek-flash`. `llm_chat` writes the first choice into the caller's 8192-byte `char` buffer, including a trailing zero. An oversized answer raises `AgError`.
HTTP failures, timeouts, malformed responses, and oversized responses raise
`AgError`. Configure `timeout`, `max_response_bytes`, and `base_url` when
creating the module. No request is sent unless the program includes `<llm.h>` and
the host registers that module. The API key never appears in AgLang source or
error messages. Network access still needs to be restricted by the embedding
application when running untrusted programs.

Other host modules can use `HostModule`, `HostFunction`, and `AgType`, then be
passed to `run(..., modules={"name": module})`. Use `#include <name.h>` in AgLang and omit `.h` from the Python key. Included declarations undergo
the same static type checks as AgLang declarations; host arguments and return
values are validated at the call boundary.

For AgLang source libraries, pass `libraries={"utils": source}` to `compile` or `run` and write `#include "utils.h"`. Libraries cannot define `main`. See [source libraries](docs/python-api.md#aglang-source-libraries).

Header includes register declarations with unique function IDs within each program.
Static checking binds every call to its declaration's ID, including built-ins.
Execution dispatches through one ID-indexed function table to an AgLang body
or a Python implementation; host functions do not intercept calls by name.
IDs are internal to one parsed program, not persistent module identifiers.

Each `HostFunction` declares a tuple of parameter `AgType` objects, a return
`AgType`, and a Python callable. Structure declarations in `HostModule.structs`
are ordered: fields may reference primitives and previously declared structures.
The callable receives structures as dictionaries and array parameters as
`AgRef` pointers. Fixed array fields map to exact-length lists. Use `None` for `void` results.
Arguments and results are copied by value. Pointer values share their targets. Host callbacks are trusted code, not isolated by the interpreter.
Their internal work and external effects require host-enforced budgets;
`requests` timeouts bound network inactivity, not total execution time. No
automatic retry or rollback is performed. The default CLI does not register
any modules: use `python -m examples.llm.aglang_llm` or the Python embedding API to run
the LLM example.

### More runnable examples

The [linked-list example](examples/basics/linked_list.ag) builds and frees a list
using `Node *`, `->`, `alloc(Node)`, and `free`. Run it with
`python -m aglang examples/basics/linked_list.ag`; it prints `42`. Pointers refer
only to AgLang-managed storage. Python can access them through `AgRef`.

From the repository root:

```powershell
python -m examples.react.react_demo
python -m examples.engine.engine_demo
```

- **Algorithms:** [insertion sort](examples/algorithms/insertion_sort.ag) checks
  the sorted array and prints `1`, while [greedy interval selection](examples/algorithms/greedy.ag)
  prints the maximum count `4`. [BFS](examples/algorithms/bfs.ag) and
  [A*](examples/algorithms/astar.ag) both print the shortest distance `14` on
  the same grid. Run any file with `python -m aglang examples/algorithms/<name>.ag`.
  The [sorting pipeline](examples/algorithms/sort_pipeline.py) accepts a JSON
  array on stdin and emits the sorted array on stdout. Try
  `'[7,-2,4,4,0]' | python -m examples.algorithms.sort_pipeline`.
- **ReAct:** [`react.ag`](examples/react/react.ag) owns the action/observation loop
  and handles at most three model turns. [`react_demo.py`](examples/react/react_demo.py)
  parses model replies and supplies a local, read-only museum lookup. The
  default scripted model runs without an API key or network. To try DeepSeek,
  install the LLM requirements, set `DEEPSEEK_API_KEY`, and add `--live` to the
  command. The model can only request a lookup or provide an answer; it cannot
  execute arbitrary commands.
- **Engine:** [`engine_demo.py`](examples/engine/engine_demo.py) owns the frame loop
  and applies each returned `Decision`. It reuses one VM and two `AgRef` objects
  across frames. Python updates the observation and AgLang records the frame
  count and last position. The host binds `decide(AgentState *, const Observation *)` from
  [`engine.ag`](examples/engine/engine.ag), which has no `main` and calls the Python
  `can_move` callback before deciding to move. Both pointer arguments share
  storage with Python. The returned `Decision` is a dictionary copied by value.

The full suite includes LLM tests. Install the optional dependency first.
The tests use mocks and a local HTTP server and require no API key.

```powershell
python -m pip install -r examples/llm/requirements-llm.txt
python -m unittest -v
```
