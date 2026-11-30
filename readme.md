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

Requires Python 3.10 or later; no third-party dependencies are needed.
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
before execution and prints only the integer returned by `main()` to stdout.
A successful run exits with status 0 (not the AgLang return value); language
and file errors go to stderr and exit with status 1. Invalid command-line
arguments exit with status 2.

The implementation supports the guide's primitive types, structures, immutable
lists, functions, lexical scopes, control flow, checked 64-bit arithmetic, and
length built-ins. It does not expose external host capabilities. The Python API
is `aglang.run(source)`, returning an integer or raising `aglang.AgError`.

This reference implementation limits source size to 1,000,000 characters, call
depth to 64, execution work to 1,000,000 units, individual aggregate allocation
to 1,000,000 units, and cumulative aggregate allocation to 8,000,000 units.
String allocation units are UTF-8 bytes; list/structure units are element/field
slots. These are conservative logical budgets, not an operating-system memory
quota or a process-isolation boundary. Deep syntax/value nesting may also reach
Python's recursion limit and is reported as a resource error. Run untrusted
input in an independently isolated process when hard isolation is required.

Run the regression tests:

```powershell
python -m unittest -v
```