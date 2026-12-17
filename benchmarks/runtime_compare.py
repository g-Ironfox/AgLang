r"""Reproducible Windows comparison: Python VM / ctypes C VM / C SDK / native C.

No third-party benchmark dependencies. Requires Python 3.10+ and GCC.
Run: .venv\Scripts\python.exe benchmarks\runtime_compare.py
"""
from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = """
long long identity(int n) { return n + 1; }
long long sum(int n) { long long s=0; for(int i=0;i<n;++i)s+=i; return s; }
long long branch(int n) {
    long long s=0;
    for(int i=0;i<n;++i) { if(i%3==0)s+=i*7; else s-=i; }
    return s;
}
long long array(int n) {
    long long a[2048]; long long s=0;
    for(int i=0;i<n;++i)a[i]=i*3+1;
    for(int i=0;i<n;++i)s+=a[i];
    return s;
}
long long fib(int n) { if(n<2)return n; return fib(n-1)+fib(n-2); }
"""
CASES = [
    ('identity', 'identity', 41, 42),
    ('sum_0', 'sum', 0, 0),
    ('sum_100', 'sum', 100, 4950),
    ('sum_5000', 'sum', 5000, 12497500),
    ('sum_50000', 'sum', 50000, 1249975000),
    ('branch_5000', 'branch', 5000, sum(i*7 if i%3==0 else -i for i in range(5000))),
    ('array_2048', 'array', 2048, 2048*(3*2048-1)//2),
    ('fib_12', 'fib', 12, 144),
]
BACKENDS = ['python-vm', 'python-c-vm', 'c-sdk', 'native-c']
SIZES = [0, 1000, 100000, 200000, 1000000]

class Counters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in
        ('peak_rss', 'rss', 'qpp', 'qpc', 'qnpp', 'qnpc', 'pagefile', 'peakpagefile', 'private')]

def memory():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    p = ctypes.WinDLL('psapi', use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    p.GetProcessMemoryInfo.restype = wintypes.BOOL
    c = Counters(); c.cb = ctypes.sizeof(c)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {name: getattr(c, name) for name in ('rss', 'peak_rss', 'private')}

def python_worker(backend, mode, dll, size):
    base = memory()
    from aglang import compile as ag_compile
    if backend == 'python-vm':
        from python_runtime.vm import AgVM as VM
    else:
        import c_runtime.aglang_c as bridge
        bridge._build_native_library = lambda source, header: Path(dll)
        VM = bridge.AgCVM
    t = time.perf_counter(); program = ag_compile(SOURCE)
    compile_ms = (time.perf_counter()-t)*1000
    t = time.perf_counter(); vm = VM(program)
    init_ms = (time.perf_counter()-t)*1000
    warm = vm.function('identity')
    t = time.perf_counter(); assert warm(41) == 42
    first_ms = (time.perf_counter()-t)*1000
    out = dict(process_base=base, compile_ms=compile_ms, vm_init_ms=init_ms,
               first_call_ms=first_ms, ready=memory())
    if mode == 'memory':
        t = time.perf_counter(); ref = vm.alloc('long long', size) if size else None
        out['alloc_ms'] = (time.perf_counter()-t)*1000
        out['allocated'] = memory()
        t = time.perf_counter()
        for i in range(0, size, 512): ref[i] = i+1
        if size:
            assert ref[0] == 1
            if size > 1: assert ref[size-1] == (size if (size-1)%512 == 0 else 0)
        out['touch_ms'] = (time.perf_counter()-t)*1000
        out['touched'] = memory()
        t = time.perf_counter()
        if ref is not None: vm.free(ref)
        out['free_ms'] = (time.perf_counter()-t)*1000
        out['freed'] = memory()
    else:
        rows = []
        for name, fn_name, n, expected in CASES:
            fn = vm.function(fn_name)
            assert fn(n) == expected, name
            calls = 1
            while True:
                t = time.perf_counter()
                for _ in range(calls): result = fn(n)
                elapsed = time.perf_counter()-t
                assert result == expected, name
                if elapsed >= .08 or calls >= 16777216: break
                calls = int(calls*max(2, min(16, .10/max(elapsed, 1e-8))))
            rows.append(dict(name=name, calls=calls, elapsed_ms=elapsed*1000,
                             ns_per_call=elapsed*1e9/calls, result=result))
        out['cases'] = rows
    vm.close()
    return out

def checked(command, **kwargs):
    r = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", **kwargs)
    if r.returncode:
        raise RuntimeError(f"Command failed: {command}\n{r.stdout}\n{r.stderr}")
    return r

def build(directory):
    from aglang import compile as ag_compile
    import c_runtime.aglang_c as bridge
    dll = directory/'aglang_benchmark.dll'
    exe = directory/'native_host.exe'
    gcc = os.environ.get('CC', 'gcc')
    commands = [[gcc, '-std=c11', '-O2', '-shared', str(ROOT/'c_runtime/aglang_c_runtime.c'), '-o', str(dll)]]
    t = time.perf_counter(); checked(commands[0]); dll_build_ms = (time.perf_counter()-t)*1000
    # Use the project's actual translator, not handwritten optimized VM bytecode.
    bridge._build_native_library = lambda source, header: dll
    program = ag_compile(SOURCE)
    with bridge.AgCVM(program) as vm:
        text = ['#include "aglang_c_runtime.h"']
        names = list(vm._functions_by_name)
        for name in names:
            idx = vm._function_ids[program._funcs[name].id]
            text.append(f'#define ID_{name} {idx}')
            d = vm._descriptor_array[idx]
            text.append(f'static const AgInstruction code_{idx}[] = {{')
            text += [f'{{{ins.opcode}, {ins.operand}LL, {ins.line}}},' for ins in vm._codes[idx][:d.count]]
            text.append('};')
        text.append('static const AgFunction generated_functions[] = {')
        for idx, d in enumerate(vm._descriptor_array):
            text.append(f'{{code_{idx}, {d.count}, {d.local_count}, {d.parameter_count}, {d.return_count}, NULL, "{d.name.decode()}"}},')
        text += ['};', f'#define FUNCTION_COUNT {len(names)}',
                 'static const struct { const char *name; int id; int n; int64_t expected; } cases[] = {']
        text += [f'{{"{name}", ID_{fn}, {n}, {expected}LL}},' for name, fn, n, expected in CASES]
        text += ['};', f'#define CASE_COUNT {len(CASES)}']
        (directory/'generated_bytecode.h').write_text('\n'.join(text)+'\n', encoding='ascii')
    commands.append([gcc, '-std=c11', '-O2', '-Wall', '-Wextra', '-I', str(ROOT/'c_runtime'), '-I', str(directory),
                     str(ROOT/'benchmarks/native_host.c'), '-o', str(exe), '-lpsapi'])
    t = time.perf_counter(); r = checked(commands[1]); host_build_ms = (time.perf_counter()-t)*1000
    if r.stderr: print(r.stderr, file=sys.stderr)
    return dll, exe, dict(commands=commands, dll_build_ms=dll_build_ms, host_build_ms=host_build_ms,
                          compiler=checked([gcc, '--version']).stdout.splitlines()[0])

def run_worker(backend, mode, dll, exe, size=0):
    if backend.startswith('python'):
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', backend, mode, str(dll), str(size)]
    else: command = [str(exe), mode, backend, str(dll), str(size)]
    t = time.perf_counter(); r = checked(command); wall = (time.perf_counter()-t)*1000
    row = json.loads(r.stdout)
    row.update(backend=backend, mode=mode, count=size, process_wall_ms=wall)
    return row

def summarize(raw):
    timing, mem = {}, {}
    for b in BACKENDS:
        samples = [r for r in raw if r['backend']==b and r['mode']=='time']
        timing[b] = {}
        for name, _, _, _ in CASES:
            ns = [next(c['ns_per_call'] for c in r['cases'] if c['name']==name) for r in samples]
            timing[b][name] = dict(median_ns=statistics.median(ns), min_ns=min(ns), max_ns=max(ns), samples=len(ns))
        mem[b] = {}
        for size in SIZES:
            samples = [r for r in raw if r['backend']==b and r['mode']=='memory' and r['count']==size]
            summary = {}
            for stage in ('process_base', 'ready', 'allocated', 'touched', 'freed'):
                summary[stage] = {k: statistics.median(r[stage][k] for r in samples) for k in ('rss', 'peak_rss', 'private')}
            for key in ('alloc_ms', 'touch_ms', 'free_ms', 'vm_init_ms', 'first_call_ms', 'process_wall_ms'):
                summary[key] = statistics.median(r[key] for r in samples)
            for metric in ('rss', 'private'):
                summary[f'allocation_{metric}_delta'] = statistics.median(r['touched'][metric]-r['ready'][metric] for r in samples)
            mem[b][str(size)] = summary
    return dict(timing=timing, memory=mem)

def report(path, summary, metadata):
    t, mem = summary['timing'], summary['memory']
    lines = ['# AgLang runtime comparison', '', f"Local run: {metadata['timestamp']}", '',
             'All execution times are **microseconds per top-level call**, median of fresh-process samples.',
             'Ranges are the minimum–maximum batch averages, not per-call latency percentiles.', '',
             '| Case | Python VM µs | Python → C VM µs | C → C VM µs | Native C µs | C SDK / native | ctypes / C SDK |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, _, _, _ in CASES:
        ns = [t[b][name]['median_ns'] for b in BACKENDS]
        lines.append('| '+name+' | '+' | '.join(f'{n/1000:.4f}' for n in ns)+f' | {ns[2]/ns[3]:.1f}× | {ns[1]/ns[2]:.2f}× |')
    lines += ['', '## Timing sample ranges (µs/call)', '', '| Case | Python VM | Python → C VM | C → C VM | Native C |', '|---|---:|---:|---:|---:|']
    for name, _, _, _ in CASES:
        lines.append('| '+name+' | '+' | '.join(f"{t[b][name]['min_ns']/1000:.4f}–{t[b][name]['max_ns']/1000:.4f}" for b in BACKENDS)+' |')
    lines += ['', '## Process memory after page touch', '',
              'Each size is measured in separate processes. Values are MiB, median of samples.',
              'Every 512th 64-bit slot is written (one write per 4 KiB of packed data).', '',
              '| Slots | Payload MiB | Python VM RSS / private | Python → C VM RSS / private | C → C VM RSS / private | Native C RSS / private |',
              '|---:|---:|---:|---:|---:|---:|']
    for size in SIZES:
        lines.append(f'| {size:,} | {size*8/1048576:.3f} | '+' | '.join(f"{mem[b][str(size)]['touched']['rss']/1048576:.2f} / {mem[b][str(size)]['touched']['private']/1048576:.2f}" for b in BACKENDS)+' |')
    lines += ['', '## Allocation RSS / private increments relative to warmed VM', '',
              '| Slots | Python VM | Python → C VM | C → C VM | Native C |', '|---:|---:|---:|---:|---:|']
    for size in SIZES:
        lines.append(f'| {size:,} | '+' | '.join(f"{mem[b][str(size)]['allocation_rss_delta']/1048576:.2f} / {mem[b][str(size)]['allocation_private_delta']/1048576:.2f}" for b in BACKENDS)+' |')
    lines += ['', '## Allocation / page-touch / free times (ms)', '',
              '| Slots | Python VM | Python → C VM | C → C VM | Native C |','|---:|---:|---:|---:|---:|']
    for size in SIZES[1:]:
        lines.append(f'| {size:,} | '+' | '.join(' / '.join(f'{mem[b][str(size)][key]:.4f}' for key in ('alloc_ms','touch_ms','free_ms')) for b in BACKENDS)+' |')
    lines += ['', '## Methodology and limits', '',
              '- Windows working set is labeled RSS for brevity; private means process private committed bytes (PrivateUsage), not private resident memory.',
              '- All correctness results are checked. No automatic fallback: explicit Python VM or C VM is selected.',
              '- Both C VM hosts load the exact same GCC -O2 DLL and run the exact frontend-generated bytecode, with identical fuel/memory limits.',
              '- Native C is compiled with -O2; noinline/noipa prevents cross-call hoisting but normal intra-function optimization is allowed. It does not implement VM safety checks or fuel metering.',
              '- Adaptive batches target at least 80 ms (except extremely fast calls hit a 16M-call cap). No GC disabling; default GC behavior is retained.',
              '- Execution excludes source compilation, VM construction and the first warmup call; it includes host dispatch/FFI and result conversion where applicable.',
              '- C SDK loads the DLL using LoadLibrary/GetProcAddress; its measured path contains a native indirect API call, not Python.',
              '- Memory uses zeroed signed 64-bit slots plus page writes, NOT densely populated unique Python integers. Python zero values share objects; RSS is not bytes per logical language integer.',
              '- Alloc timings exclude page-touch work; do not compare calloc latency as the cost of fully materializing all bytes.',
              '- Process peak RSS is recorded in raw JSON. Absolute working set and freed-memory behavior depend on OS/allocator caching.',
              '- Source/bytecode generation and DLL/compiler times are recorded separately; compiler cost is not part of steady-state runtime timing.',
              '- Backend order is shuffled within rounds with a fixed seed. Results are single-threaded, single-host observations, not hard real-time latency guarantees.', '',
              '## Environment', '', '```json', json.dumps(metadata, indent=2, ensure_ascii=False), '```', '']
    path.write_text('\n'.join(lines), encoding='utf-8')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', nargs=4, metavar=('BACKEND','MODE','DLL','SIZE'))
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--memory-rounds', type=int, default=3)
    ap.add_argument('--output', type=Path, default=ROOT/'benchmarks/results'/datetime.now().strftime('%Y%m%d-%H%M%S'))
    args = ap.parse_args()
    if os.name != 'nt': ap.error('This harness measures Windows process memory and requires Windows.')
    if args.worker:
        b, mode, dll, size = args.worker
        print(json.dumps(python_worker(b, mode, dll, int(size))))
        return
    if args.rounds < 1 or args.memory_rounds < 1: ap.error('round counts must be positive')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    dll, exe, build_info = build(out)
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    metadata = dict(timestamp=datetime.now().astimezone().isoformat(), python=sys.version,
                    platform=platform.platform(), cpu=cpu, timing_rounds=args.rounds, memory_rounds=args.memory_rounds,
                    source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(), source=SOURCE,
                    runtime_sha256=hashlib.sha256((ROOT/'c_runtime/aglang_c_runtime.c').read_bytes()).hexdigest(),
                    git_head=checked(['git','rev-parse','HEAD']).stdout.strip(),
                    git_status=checked(['git','status','--short']).stdout, **build_info)
    raw=[]; rng=random.Random(20261217)
    jobs=[]
    for mode, rounds in [('time',args.rounds), ('memory',args.memory_rounds)]:
        for repeat in range(rounds):
            group=[(b,mode,size,repeat) for size in ([0] if mode=='time' else SIZES) for b in BACKENDS]
            rng.shuffle(group); jobs.extend(group)
    for index,(b,mode,size,repeat) in enumerate(jobs,1):
        print(f'[{index}/{len(jobs)}] {b} {mode} n={size} round={repeat+1}',flush=True)
        row=run_worker(b,mode,dll,exe,size);row['round']=repeat;raw.append(row)
        (out/'raw.json').write_text(json.dumps(dict(metadata=metadata,samples=raw),indent=2),encoding='utf-8')
    summary=summarize(raw)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report(out/'REPORT.md',summary,metadata)
    print(f'REPORT: {out/"REPORT.md"}',flush=True)

if __name__ == '__main__': main()

