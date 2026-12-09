#!/usr/bin/env python3
"""Serial real-proof comparison of iterative Fibonacci over wrapping 32-bit words."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    'rwasm-unmetered': {'fuel_metering': False, 'register_ir': False},
    'rwasm-ir-unmetered': {'fuel_metering': False, 'register_ir': True},
    'rwasm-metered': {'fuel_metering': True, 'register_ir': False},
    'rwasm-ir-metered': {'fuel_metering': True, 'register_ir': True},
    'rwasm-runtime-init': {'fuel_metering': False, 'register_ir': False, 'preinitialize': False},
    'rwasm-ir-runtime-init': {'fuel_metering': False, 'register_ir': True, 'preinitialize': False},
    'openvm-native-rv32': None,
    'powdr-wasm': None,
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/fib32-comparison')
parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--warmups', type=int, default=1)
parser.add_argument('--repetitions', type=int, default=3)
parser.add_argument('--timeout', type=int, default=300)
parser.add_argument('--sizes', default='1000,10000')
parser.add_argument('--backends', default=','.join(PROFILES))
parser.add_argument('--powdr-binary', type=Path, default=ROOT / 'artifacts/powdr-app/powdr-wasm')
args = parser.parse_args()
try:
    sizes = [int(n) for n in args.sizes.split(',')]
except ValueError:
    parser.error('sizes must be comma-separated iteration counts')
if not sizes or len(set(sizes)) != len(sizes) or any(n < 0 or n > 1_000_000 for n in sizes):
    parser.error('sizes must be distinct values from 0 to 1,000,000')
selected = args.backends.split(',')
if len(set(selected)) != len(selected) or any(b not in PROFILES for b in selected):
    parser.error('unknown or repeated backend')
if min(args.threads, args.repetitions, args.timeout) < 1 or args.warmups < 0:
    parser.error('invalid worker/sample/timeout count')
profiles = {b: PROFILES[b] for b in selected}
out = args.output.resolve()
if out.exists():
    parser.error('output exists; choose a new directory')
out.mkdir(parents=True)
code = out / 'code'
code.mkdir()
env = dict(os.environ, RUSTC_WRAPPER='', RAYON_NUM_THREADS=str(args.threads), TOKIO_WORKER_THREADS=str(args.threads))

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, (a + b) & 0xffffffff
    return a

def run(command, label, success=True):
    log_path = out / (label + '.log')
    with log_path.open('w') as log:
        start = time.perf_counter()
        child = subprocess.Popen([str(x) for x in command], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        timer = threading.Timer(args.timeout, child.kill)
        timer.start()
        try:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
        finally:
            timer.cancel()
    if (child.returncode == 0) != success:
        raise RuntimeError('{}: exit {}\n{}'.format(label, child.returncode, log_path.read_text()[-3000:]))
    return {'wall_ms': (time.perf_counter() - start) * 1000,
            'peak_rss_bytes': usage.ru_maxrss * (1024 if os.uname().sysname == 'Linux' else 1)}

for name, path in {
    'rwasm-fib-bench': ROOT / 'target/release/rwasm-fib-bench',
    'openvm-app-bench': ROOT / 'target/release/openvm-app-bench',
    'fib32.wasm': ROOT / 'artifacts/fib32/fib32.wasm',
    'fib32-rv32.elf': ROOT / 'artifacts/fib32/fib32-rv32.elf',
}.items():
    shutil.copy2(str(path), str(code / name))
powdr = None
if 'powdr-wasm' in profiles:
    build = json.loads((ROOT / 'artifacts/powdr-app/build.json').read_text())
    assert sha(args.powdr_binary) == build['binary_sha256'], 'powdr binary differs from recorded build'
    shutil.copy2(str(args.powdr_binary), str(code / 'powdr-wasm'))
    powdr = build
for name, options in profiles.items():
    if options is not None:
        profiles[name] = dict(stack_cache=True, preinitialize=True, optimize_memory=True)
        profiles[name].update(options)
        write(out / (name + '-options.json'), profiles[name])
for n in sizes:
    context = {'input': list(struct.pack('<II', n, fib(n))), 'return_data': [], 'state': 0, 'max_output_bytes': 4096}
    write(out / ('input-{}.json'.format(n)), context)

def command(backend, mode, n, receipt, report=None, guest=None, context=None, options=None):
    if backend.startswith('rwasm-'):
        cmd = [code / 'rwasm-fib-bench', mode, guest or code / 'fib32.wasm', n,
               options or out / (backend + '-options.json'), receipt]
    else:
        cmd = ([code / 'powdr-wasm', 'bench'] if backend == 'powdr-wasm' else [code / 'openvm-app-bench'])
        cmd += [mode, guest or code / ('fib32.wasm' if backend == 'powdr-wasm' else 'fib32-rv32.elf'),
                context or out / ('input-{}.json'.format(n)), 0, receipt]
    return cmd + ([report] if report is not None else [])

sources = [ROOT / p for p in ['Cargo.toml', 'Cargo.lock', 'Makefile', 'rust-toolchain.toml']]
for pattern in ['crates/**/*.rs', 'crates/*/Cargo.toml', 'benchmarks/native/**/*.rs', 'benchmarks/native/Cargo.toml', 'benchmarks/fib32/**/*', 'benchmarks/scripts/compare-fib32.py', 'benchmarks/powdr-app/adapter.rs']:
    sources += [p for p in ROOT.glob(pattern) if p.is_file() and 'target' not in p.relative_to(ROOT).parts]
fingerprint = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(sources))}
def hardware(key):
    try:
        result = subprocess.run(['sysctl', '-n', key], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    except OSError:
        return None
metadata = {'schema': 'rwasm-zkvm/fib32-comparison/v1', 'measured_at_utc': datetime.now(timezone.utc).isoformat(),
            'word_bits': 32, 'arithmetic': 'wrapping', 'algorithm': 'iterative Fibonacci, F(0)=0, F(1)=1',
            'sizes': sizes, 'results': {str(n): fib(n) for n in sizes}, 'profiles': profiles,
            'threads': args.threads, 'warmups': args.warmups, 'repetitions': args.repetitions,
            'host': {'cpu': hardware('machdep.cpu.brand_string'), 'memory_bytes': hardware('hw.memsize'), 'os': os.uname().sysname, 'arch': os.uname().machine},
            'source_files_sha256': fingerprint, 'binaries_sha256': {p.name: sha(p) for p in code.iterdir()},
            'openvm': 'v2.1.0, app_params_with_100_bits_security(20), CPU, unaggregated', 'powdr_build': powdr,
            'public_values': {'rwasm': 32, 'native_openvm_and_powdr': 64},
            'statement': 'F(n) modulo 2^32; rWasm publishes result, native/powdr assert result against committed input claim and reveal success'}
write(out / 'run.json', metadata)
samples = []
for n in sizes:
    for repetition in range(-args.warmups, args.repetitions):
        for backend in profiles:
            label = '{}-{}-{}'.format(n, backend, repetition)
            print('Running ' + label, flush=True)
            receipt, report = out / (label + '.bin'), out / (label + '.json')
            process = run(command(backend, 'prove', n, receipt, report), label)
            data = json.loads(report.read_text())
            assert data['verified']
            if backend.startswith('rwasm-'):
                assert data['result'] == fib(n) and data['full_memory_matched'] and data['outcome']['trap'] is None
            else:
                assert data['outcome'] == {'exit_code': 0, 'output': []}
            fresh = run(command(backend, 'verify', n, receipt), label + '-verify')
            data.update(process, n=n, result=fib(n), backend=backend, repetition=repetition, warmup=repetition < 0,
                        verified_in_separate_process=True, fresh_verification_process=fresh)
            data['online_ms'] = data['preparation_ms'] + data['proving_ms'] + data['verification_ms']
            write(report, data)
            samples.append(data)

# Mutate a valid i32.add into i32.xor in the recurrence, retaining valid Wasm.
wasm = bytearray((code / 'fib32.wasm').read_bytes())
pattern = b'\x20\x01\x20\x02\x6a'
assert wasm.count(pattern) == 1
wasm[wasm.index(pattern) + 4] = 0x73
(out / 'changed.wasm').write_bytes(wasm)
elf = bytearray((code / 'fib32-rv32.elf').read_bytes())
shoff = struct.unpack_from('<I', elf, 32)[0]
entsize, count = struct.unpack_from('<HH', elf, 46)
patched = False
for i in range(count):
    _, kind, flags, _, offset, size = struct.unpack_from('<IIIIII', elf, shoff + i * entsize)
    if kind == 1 and flags & 4:
        for pos in range(offset, offset + size - 3, 4):
            word = struct.unpack_from('<I', elf, pos)[0]
            if word & 0x7f in (0x13, 0x17, 0x37):
                struct.pack_into('<I', elf, pos, word ^ (1 << 20))
                patched = True
                break
    if patched:
        break
assert patched
(out / 'changed.elf').write_bytes(elf)
n = sizes[0]
context = json.loads((out / ('input-{}.json'.format(n))).read_text())
changed_n = dict(context, input=list(struct.pack('<II', n ^ 1, fib(n))))
changed_claim = dict(context, input=list(struct.pack('<II', n, fib(n) ^ 1)))
write(out / 'changed-input.json', changed_n)
write(out / 'changed-claim.json', changed_claim)
checks = {}
for backend, options in profiles.items():
    receipt = out / ('{}-{}-0.bin'.format(n, backend))
    run(command(backend, 'verify', n ^ 1 if options is not None else n, receipt, context=out / 'changed-input.json'), backend + '-reject-input', False)
    run(command(backend, 'verify', n, receipt, guest=out / ('changed.elf' if backend == 'openvm-native-rv32' else 'changed.wasm')), backend + '-reject-code', False)
    trailing = out / (backend + '-trailing.bin')
    trailing.write_bytes(receipt.read_bytes() + b'x')
    run(command(backend, 'verify', n, trailing), backend + '-reject-trailing', False)
    checks[backend] = {'changed_input_rejected': True, 'changed_code_rejected': True, 'trailing_receipt_rejected': True}
    if options is not None:
        for field in ['fuel_metering', 'register_ir', 'preinitialize']:
            settings = out / (backend + '-changed-' + field + '.json')
            write(settings, dict(options, **{field: not options[field]}))
            run(command(backend, 'verify', n, receipt, options=settings), backend + '-reject-' + field, False)
            checks[backend]['changed_' + field + '_rejected'] = True
    else:
        run(command(backend, 'verify', n, receipt, context=out / 'changed-claim.json'), backend + '-reject-claim', False)
        run(command(backend, 'prove', n, out / (backend + '-wrong-claim.bin'), out / (backend + '-wrong-claim.json'), context=out / 'changed-claim.json'), backend + '-reject-wrong-computation-claim', False)
        checks[backend].update(changed_claim_rejected=True, wrong_computation_claim_cannot_prove=True)
rows = []
for n in sizes:
    for backend in profiles:
        data = [s for s in samples if s['n'] == n and s['backend'] == backend and not s['warmup']]
        row = {'n': n, 'backend': backend, 'result': fib(n)}
        for key in ['proving_ms', 'verification_ms', 'online_ms', 'wall_ms', 'peak_rss_bytes', 'receipt_bytes']:
            values = [s[key] for s in data]
            row[key] = {'min': min(values), 'median': statistics.median(values), 'max': max(values)}
        m = data[0].get('metrics', data[0])
        row.update(trace_cells=m['padded_trace_cells'], static_instructions=m.get('lowering', {}).get('openvm_instructions', data[0].get('static_instructions')),
                   dynamic_instructions=data[0]['dynamic_instructions'])
        rows.append(row)
assert all(sha(ROOT / path) == value for path, value in fingerprint.items()), 'measured source changed during run'
write(out / 'summary.json', dict(metadata, complete=True, samples=samples, rows=rows, adversarial_checks=checks))
for row in rows:
    print('{} {:24} prove={:.3f}s dynamic={} cells={}'.format(row['n'], row['backend'], row['proving_ms']['median'] / 1000, row['dynamic_instructions'], row['trace_cells']))
