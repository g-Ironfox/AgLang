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
python aglang.py examples\energy.ag
```

The included example prints `70`. The interpreter checks the entire program
before execution and prints only the JSON value returned by `main()` to stdout.
A successful run exits with status 0 (not the AgLang return value); language
and file errors go to stderr and exit with status 1. Invalid command-line
arguments exit with status 2.

The implementation supports C-style declarations, arrays, structures, functions,
lexical scopes, `if`/`while`/`for`, `break`/`continue`, compound assignments,
checked 64-bit arithmetic, and length built-ins. External host
capabilities require explicit module registration and import. The Python API is `aglang.run(source, modules=...)`, returning an
entry value or raising `aglang.AgError`; `modules` is optional and keyword-only.

### Engine entry point

The entry point is deliberately fixed at `int main()` with no parameters. It
returns the integer result of one execution step. Environment state and actions
are supplied through explicitly registered host modules and injected functions;
the host owns scheduling and persists state between steps. Structures and arrays
remain available to ordinary functions and typed host calls, but do not cross
the `main` boundary. `python -m aglang_llm` follows the same entry contract.

This reference implementation limits source size to 1,000,000 characters, call
depth to 64, execution work to 1,000,000 units, individual aggregate allocation
to 1,000,000 units, and cumulative aggregate allocation to 8,000,000 units.
String allocation units are UTF-8 bytes; array/structure units are element/field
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
The callable receives structures as `HostStruct(name, fields)` and arrays as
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
