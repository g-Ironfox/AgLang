# AGLang

AgLang is a sandboxed language for agents in virtual environments, designed to make decision operators easy to write, execute, and evolve.

AgLang aims to reduce the complexity of agent decision logic , making agent evolution more trustworthy:

- **No complex, agent-managed development toolchain**: agents work within a platform-provided, stable execution environment instead of installing compilers, switching language versions, or managing dependencies and configuration. This avoids toolchain conflicts caused by agents changing their environment, and prevents code rollback from restoring a version that no longer matches that environment.
- **Lightweight execution**: a small runtime keeps startup, deployment, and execution overhead low.
- **Controlled execution**: explicit capabilities and resource limits constrain how decision logic interacts with its environment.
- **Simple environment integration**: a consistent interface connects decision logic to virtual environments for testing and execution.
- **Low-cost recovery and rollback**: a small, simple execution environment limits the dependencies, configuration, and runtime state that must be tracked and restored. Versioned decision logic can be replaced or reverted together with its stable execution context, without reconstructing a complex development environment.
- **Friendly for LLM**: Similar to CLang , easy reading and writing with low learning cost and loss for LLM

## Documentation

Read the [AgLang User Guide](docs/language-design.md) for syntax, types, functions, structures, lists, and execution rules.

## Python interpreter

Requires Python 3.10 or later; the core interpreter has no third-party dependencies.
Save a UTF-8 program with the `.ag` extension and define `int main()`:

```c
int main() {
    return 6 * 7;
}
```

```powershell
python aglang.py examples\energy.ag
```

The included example prints `70`. The interpreter checks the entire program
before execution and prints only the JSON value returned by `main()` to stdout.
A successful run exits with status 0 (not the AgLang return value); language
and file errors go to stderr and exit with status 1. Invalid command-line
arguments exit with status 2.

The implementation supports the guide's primitive types, structures, immutable
lists, functions, lexical scopes, control flow, checked 64-bit arithmetic, and
length built-ins. External host capabilities require explicit module registration
and import. The Python API is `aglang.run(source, modules=...)`, returning an
entry value or raising `aglang.AgError`; `modules` is optional and keyword-only.

### Structured state operators

An entry point may accept zero or one parameter and return any non-`void`
value. Existing `int main()` programs remain unchanged. A state operator can
declare `State main(State state)`; the host owns the loop and stores or injects
state between calls. Input/output types may differ, for example to separate
observations, persistent state, and pending actions.

```python
from pathlib import Path
from aglang import run

source = Path("examples/state.ag").read_text(encoding="utf-8")
state = {"energy": 80, "visited": [1, 2, 3]}
state = run(source, input=state)  # energy: 70
state = run(source, input=state)  # energy: 60
```

Structures use plain dictionaries recursively at the entry boundary. Values
are copied and checked against the declared types, including exact fields,
64-bit integer ranges, and existing resource budgets. Omitting required input
or supplying input to a parameterless entry is an error. Host callbacks keep
their existing `HostStruct` representation.

```powershell
python aglang.py examples\state.ag --input examples\state.json
Get-Content examples\state.json -Raw | python aglang.py examples\state.ag --input -
```

Both commands print `{"energy": 70, "visited": [1, 2, 3]}`. JSON input is
limited to 1,000,000 characters and rejects duplicate keys and nonstandard
constants. `python -m aglang_llm` also supports `--input` with the same semantics.
No scheduler or tool protocol is implicitly installed; authorized host modules
remain the way to interact with the environment during a step.

This reference implementation limits source size to 1,000,000 characters, call
depth to 64, execution work to 1,000,000 units, individual aggregate allocation
to 1,000,000 units, and cumulative aggregate allocation to 8,000,000 units.
String allocation units are UTF-8 bytes; list/structure units are element/field
slots. These are conservative logical budgets, not an operating-system memory
quota or a process-isolation boundary. Deep syntax/value nesting may also reach
Python's recursion limit and is reported as a resource error. Run untrusted
input in an independently isolated process when hard isolation is required.

### Optional host modules and DeepSeek

External capabilities are explicitly supplied by the Python host, not available
to AgLang source by default. The optional `aglang_llm` module exports the two
importable structures `LLMConfig` and `LLMMessage`, and the function `llm_chat`.
It uses the OpenAI-compatible, non-streaming Chat Completions endpoint via
`requests`. Install its separate dependency with
`python -m pip install -r requirements-llm.txt`.

The host supplies the API key and decides whether to grant the capability:

For command-line use, run the optional LLM host entry point (PowerShell):

```powershell
$env:DEEPSEEK_API_KEY = "your-api-key"
python -m aglang_llm examples\llm.ag
```

This entry point registers `llm` explicitly. Running the same example with
`python aglang.py examples\llm.ag` does not register it and reports
`unknown host module llm`. Use `--base-url` on the LLM entry point to select
another OpenAI-compatible endpoint. The key is read from the environment,
not a command-line argument. Ordinary programs still use `python aglang.py`.

For Python embedding, register the module explicitly:

```python
import os

from aglang import run
from aglang_llm import create_llm_module

with open("examples/llm.ag", encoding="utf-8") as source:
    result = run(source.read(), modules={
        "llm": create_llm_module(os.environ["DEEPSEEK_API_KEY"]),
    })
print(result)  # Number of UTF-8 bytes in the returned text.
```

The example uses `deepseek-flash`. `llm_chat` returns the first choice's text;
HTTP failures, timeouts, malformed responses, and oversized responses raise
`AgError`. Configure `timeout`, `max_response_bytes`, and `base_url` when
creating the module. No request is sent unless the program imports `llm` and
the host registers that module. The API key never appears in AgLang source or
error messages. Network access still needs to be restricted by the embedding
application when running untrusted programs.

Other host modules can use `HostModule`, `HostFunction`, and `Type`, then be
passed to `run(..., modules={"name": module})`. Imported declarations undergo
the same static type checks as AgLang declarations; host arguments and return
values are validated at the call boundary.

Imports register declarations with unique function IDs within each program.
Static checking binds every call to its declaration's ID, including built-ins.
Execution dispatches through one ID-indexed function table to an AgLang body
or a Python implementation; host functions do not intercept calls by name.
IDs are internal to one parsed program, not persistent module identifiers.

Each `HostFunction` declares a tuple of parameter `Type` objects, a return
`Type`, and a Python callable. Structure declarations in `HostModule.structs`
are ordered: fields may reference primitives and previously declared structures.
The callable receives structures as `HostStruct(name, fields)` and lists as
Python lists; return values use the same representation (`None` for `void`).
Arguments and results are copied at the boundary, preserving AgLang value
semantics. Host callbacks are trusted code, not isolated by the interpreter.
Their internal work and external effects require host-enforced budgets;
`requests` timeouts bound network inactivity, not total execution time. No
automatic retry or rollback is performed. The default CLI does not register
any modules: use `python -m aglang_llm` or the Python embedding API to run
the LLM example.

Run the regression tests:

```powershell
python -m unittest -v
```