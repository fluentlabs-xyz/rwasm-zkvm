#!/usr/bin/env python3
"""Serial chess ablations: optional fuel, register caching, initialization and memory checks."""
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
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/optimization-comparison')
parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--warmups', type=int, default=1)
parser.add_argument('--repetitions', type=int, default=3)
parser.add_argument('--timeout', type=int, default=300)
parser.add_argument('--host-cpu')
parser.add_argument('--host-memory-bytes', type=int)
parser.add_argument('--profiles', help='comma-separated profiles, applied to both chess cases')
args = parser.parse_args()
if min(args.threads, args.repetitions, args.timeout) < 1 or args.warmups < 0:
    parser.error('invalid worker/sample/timeout count')
out = args.output.resolve()
if (out / 'run.json').exists():
    parser.error('output contains a run; select a new directory')
out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, RUSTC_WRAPPER='', RAYON_NUM_THREADS=str(args.threads), TOKIO_WORKER_THREADS=str(args.threads))

def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')

def hardware(name):
    try:
        p = subprocess.run(['sysctl', '-n', name], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    except OSError:
        return None

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(command, label, success=True):
    with (out / (label + '.log')).open('w') as log:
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
        raise RuntimeError(f'{label}: exit {child.returncode}\n' + (out / (label + '.log')).read_text()[-3000:])
    return {'wall_ms': (time.perf_counter() - start) * 1000,
            'peak_rss_bytes': usage.ru_maxrss * (1024 if os.uname().sysname == 'Linux' else 1)}

code = out / 'code'
code.mkdir()
for name, source in {
    'rwasm-app-bench': ROOT / 'target/release/rwasm-app-bench',
    'rwasm-openvm': ROOT / 'target/release/rwasm-openvm',
    'openvm-app-bench': ROOT / 'target/release/openvm-app-bench',
    'chess.wasm': ROOT / 'artifacts/app-comparison/build/wasm/chess.wasm',
    'chess-rv32.elf': ROOT / 'artifacts/openvm-app/chess-rv32.elf',
}.items():
    shutil.copy2(source, code / name)
run([code / 'rwasm-app-bench', 'prepare', ROOT / 'artifacts/app-comparison/build/wasm/build.json', out / 'inputs'], 'prepare')
manifest = json.loads((out / 'inputs/cases.json').read_text())
profiles = {}
for name, switches in {
    'baseline': (True, False, False, False, False),
    'no-fuel': (False, False, False, False, False),
    'register-cache': (False, True, False, False, False),
    'preinitialized': (False, True, True, False, False),
    'optimized': (False, True, True, True, False),
    'metered-optimized': (True, True, True, True, False),
    'register-ir': (False, True, True, True, True),
    'metered-register-ir': (True, True, True, True, True),
}.items():
    profiles[name] = dict(zip(('fuel_metering', 'stack_cache', 'preinitialize', 'optimize_memory', 'register_ir'), switches))
    write(out / (name + '-options.json'), profiles[name])
profiles['native-openvm'] = None
if args.profiles:
    selected_profiles = args.profiles.split(',')
    if len(set(selected_profiles)) != len(selected_profiles) or any(p not in profiles for p in selected_profiles):
        parser.error('unknown or repeated profile')
    profiles = {p: profiles[p] for p in selected_profiles}
files = [ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', ROOT / 'rust-toolchain.toml', ROOT / 'Makefile', Path(__file__).resolve()]
for pattern in ('crates/**/*.rs', 'crates/*/Cargo.toml', 'benchmarks/native/**/*.rs', 'benchmarks/native/Cargo.toml', 'examples/apps/guests/**/*.rs', 'examples/apps/guests/**/*.toml', 'examples/apps/guests/Cargo.lock'):
    files.extend(p for p in ROOT.glob(pattern) if 'target' not in p.relative_to(ROOT).parts)
sources = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}
metadata = {'schema': 'rwasm-zkvm/optimization-ablation/v1', 'measured_at_utc': datetime.now(timezone.utc).isoformat(),
            'host': {'cpu': args.host_cpu or hardware('machdep.cpu.brand_string'), 'memory_bytes': args.host_memory_bytes or (int(hardware('hw.memsize') or '0') or None), 'os': os.uname().sysname, 'arch': os.uname().machine},
            'threads': args.threads, 'warmups': args.warmups, 'repetitions': args.repetitions,
            'profiles': profiles, 'source_files_sha256': sources,
            'binaries_sha256': {p.name: sha(p) for p in code.iterdir()},
            'openvm': 'v2.1.0', 'profile': 'app_params_with_100_bits_security(20), RV32IM CPU, unaggregated',
            'statement': 'same shared chess app and full frame; fuel-enabled profiles additionally authenticate canonical fuel',
            'service_budget': 'all rWasm profiles retain the proved canonical instruction budget; --no-fuel disables only fuel accounting'}
write(out / 'run.json', metadata)

def verify_command(profile, context, receipt, guest=None, settings=None):
    if profile == 'native-openvm':
        return [code / 'openvm-app-bench', 'verify', guest or code / 'chess-rv32.elf', context,
                manifest['header_bytes'], receipt]
    return [code / 'rwasm-openvm', 'verify-fluent', '--compiler-options', settings or out / (profile + '-options.json'),
            guest or code / 'chess.wasm', 'main', 100000000, context, receipt]

samples = []
for case in manifest['cases']:
    selected = list(profiles) if args.profiles or case['name'] == 'chess-checkmate' else ['optimized', 'metered-optimized', 'register-ir', 'metered-register-ir', 'native-openvm']
    context = out / 'inputs' / case['context']
    for repetition in range(-args.warmups, args.repetitions):
        for profile in selected:
            label = f"{case['name']}-{profile}-{repetition}"
            receipt, report = out / (label + '.bin'), out / (label + '.json')
            print('Running ' + label, flush=True)
            if profile == 'native-openvm':
                command = [code / 'openvm-app-bench', 'prove', code / 'chess-rv32.elf', context,
                           manifest['header_bytes'], receipt, report]
            else:
                command = [code / 'rwasm-app-bench', code / 'chess.wasm', context, receipt, report,
                           out / (profile + '-options.json')]
            process = run(command, label)
            data = json.loads(report.read_text())
            verification = run(verify_command(profile, context, receipt), label + '-verify')
            assert data['verified'] and data['outcome'] == {'exit_code': 0, 'output': []}
            data.update(process, case=case['name'], profile=profile, repetition=repetition,
                        warmup=repetition < 0, input_sha256=case['input_sha256'],
                        verified_in_separate_process=True, fresh_verification_process=verification)
            data['online_ms'] = data['preparation_ms'] + data['proving_ms'] + data['verification_ms']
            write(report, data)
            samples.append(data)

case = manifest['cases'][0]
context = out / 'inputs' / case['context']
changed = json.loads(context.read_text())
changed['input'][0] ^= 1
write(out / 'changed-context.json', changed)
changed_code = bytearray((code / 'chess.wasm').read_bytes())
position = changed_code.find(b'not a checkmate')
assert position >= 0
changed_code[position] ^= 1
(out / 'changed.wasm').write_bytes(changed_code)
elf = bytearray((code / 'chess-rv32.elf').read_bytes())
shoff = struct.unpack_from('<I', elf, 32)[0]
entsize, count = struct.unpack_from('<HH', elf, 46)
patched = False
for index in range(count):
    _, kind, flags, _, offset, size = struct.unpack_from('<IIIIII', elf, shoff + index * entsize)
    if kind == 1 and flags & 4:
        for position in range(offset, offset + size - 3, 4):
            word = struct.unpack_from('<I', elf, position)[0]
            if word & 0x7f in (0x13, 0x17, 0x37):
                struct.pack_into('<I', elf, position, word ^ (1 << 20))
                patched = True
                break
    if patched:
        break
assert patched
(out / 'changed.elf').write_bytes(elf)
checks = {}
for profile, options in profiles.items():
    receipt = out / f"{case['name']}-{profile}-0.bin"
    run(verify_command(profile, out / 'changed-context.json', receipt), profile + '-reject-input', False)
    trailing = out / (profile + '-trailing.bin')
    trailing.write_bytes(receipt.read_bytes() + b'x')
    run(verify_command(profile, context, trailing), profile + '-reject-trailing', False)
    run(verify_command(profile, context, receipt, guest=out / ('changed.elf' if options is None else 'changed.wasm')),
        profile + '-reject-code', False)
    if options is not None:
        changed_options = dict(options, fuel_metering=not options['fuel_metering'])
        settings = out / (profile + '-changed-options.json')
        write(settings, changed_options)
        run(verify_command(profile, context, receipt, settings=settings), profile + '-reject-fuel-mode', False)
        changed_options = dict(options, register_ir=not options['register_ir'])
        settings = out / (profile + '-changed-ir-options.json')
        write(settings, changed_options)
        run(verify_command(profile, context, receipt, settings=settings), profile + '-reject-register-ir-policy', False)
    checks[profile] = {'changed_input_rejected': True, 'trailing_receipt_rejected': True,
                       'changed_code_rejected': True, **({'changed_fuel_mode_rejected': True, 'changed_register_ir_policy_rejected': True} if options is not None else {})}
rows = []
for case in manifest['cases']:
    for profile in profiles:
        data = [s for s in samples if s['profile'] == profile and s['case'] == case['name'] and not s['warmup']]
        if not data:
            continue
        row = {'case': case['name'], 'profile': profile}
        for key in ('proving_ms', 'verification_ms', 'online_ms', 'wall_ms', 'peak_rss_bytes', 'receipt_bytes'):
            values = [s[key] for s in data]
            row[key] = {'min': min(values), 'median': statistics.median(values), 'max': max(values)}
        row['trace_cells'] = data[0].get('metrics', data[0]).get('padded_trace_cells')
        rows.append(row)
assert all(sha(ROOT / path) == value for path, value in sources.items()), 'measured source changed during run'
summary = dict(metadata, complete=True, samples=samples, rows=rows, adversarial_checks=checks)
write(out / 'summary.json', summary)
for row in rows:
    print(f"{row['case']:18} {row['profile']:18} prove={row['proving_ms']['median']/1000:.3f}s cells={row['trace_cells']}")
