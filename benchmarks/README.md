# Runtime benchmarks (Windows)

This directory compares four explicitly selected execution paths:

1. `python-vm`: Python host → `python_runtime.vm.AgVM`.
2. `python-c-vm`: Python host → `ctypes` → native C VM.
3. `c-sdk`: standalone C host → native VM C API.
4. `native-c`: standalone C host → equivalent optimized C functions (no VM).

## Reproduce

From the repository root, with a GCC-compatible `gcc` on `PATH`:

```powershell
.\.venv\Scripts\python.exe benchmarks\runtime_compare.py `
  --rounds 5 --memory-rounds 3 `
  --output benchmarks\results\my-run
```

There are no additional Python dependencies. `CC` may name a compiler executable
path; compiler commands with embedded arguments are not supported by this harness.
Use a new output directory for each run. Do not run other CPU-intensive work during
measurement. Execution is single-threaded; cores, frequency, caches and OS scheduling
are not pinned or controlled.

`runtime_compare.py` first builds one GCC `-O2` C VM DLL. Both C VM hosts load that
**same DLL**. It uses the real AgLang frontend and C translator to export the exact
same checked bytecode used by the Python SDK. Source compilation and bytecode
translation happen before the C host runs, not in the measured C execution path.
The native host uses the public functions from `aglang_c_runtime.h` through native
function pointers resolved with `LoadLibrary` / `GetProcAddress`.

The native C functions are `noinline,noipa`: GCC may optimize their bodies normally,
but must not move repeated calls out of the measurement loop. They do **not**
provide VM pointer checks, checked integer conversions, execution fuel or stack
resource metering, so native/VM ratios are whole-path comparisons, not pure
instruction-dispatch overhead measurements.

## Workloads

- Scalar identity: boundary and top-level-call overhead.
- Sum with 0, 100, 5,000 and 50,000 iterations: fixed versus loop-dependent cost.
- Branching integer arithmetic with 5,000 iterations.
- A local 2,048-element signed 64-bit array, written and summed.
- Recursive Fibonacci of 12: 465 source-function invocations per top-level call.
- Heap allocations of 0, 1,000, 100,000, 200,000 and 1,000,000 signed 64-bit slots.

Results are checked for every backend and every workload. Backend order is shuffled
within repeat rounds with a fixed seed. Timing workers run each case in adaptive
batches targeting at least 80 ms. A very long individual call may therefore be one
sample by itself; a very fast call can reach the iteration-count cap. Five fresh
processes yield five batch-average samples per backend/case. Reported min/max values
are **not** p95/p99 request latencies. Calls include the host loop, dispatch, argument
conversion and result conversion where applicable. Normal Python GC is retained.

## Memory and allocation caveats

Memory measurements use **separate fresh processes for every backend, size and
repeat**. They capture these stages:

- `process_base`: minimal host process before frontend/runtime setup.
- `ready`: VM constructed, and the first identity call completed.
- `allocated`: the requested zeroed allocation returned.
- `touched`: every 512th slot written, equivalent to one write per 4 KiB of packed
  64-bit payload. This brings lazily backed packed allocation pages into use.
- `freed`: after the public free operation returns, before VM/process destruction.

Metrics are recorded in bytes:

- `rss`: Windows working set, the closest practical process RSS metric used here.
- `private`: `PROCESS_MEMORY_COUNTERS_EX.PrivateUsage`, **private committed bytes**,
  not private RSS, and not just the logical VM heap.
- `peak_rss`: the OS-maintained process peak working set up to that stage.

Python VM zero elements share Python integer objects. Sparse page-touch values do
not model a dense buffer of distinct Python integers. Consequently these tests do
not establish a universal bytes-per-integer ratio. A dense-object workload would
need its own scenario and treatment of Python-host input buffers.

Allocation timing excludes page-touch and free timing, which are reported
separately. `calloc` may reserve/commit memory without physically faulting it in;
its returned latency alone is **not** the cost of filling all elements. Allocator
retention, page sharing and Windows residency decisions can affect both absolute
working set and post-free values. Prefer repeated samples, private commit and
stage-to-stage deltas together, rather than interpreting RSS alone.

## Files produced

- `REPORT.md`: detailed timing, sample ranges, memory, allocation tables and metadata.
- `raw.json`: every sample, actual call counts, checked results, memory stages,
  build commands, source hashes, environment and Git state.
- `summary.json`: machine-readable medians and min/max timing ranges.
- `generated_bytecode.h`, `aglang_benchmark.dll`, `native_host.exe`: local build
  artifacts (ignored by Git).

The saved `20261217-full` run replaces earlier ad-hoc small-sample comparisons.
It uses 64-bit accumulation and normal native C optimization; the earlier native
experiment's volatile loop bound is intentionally not carried over.
