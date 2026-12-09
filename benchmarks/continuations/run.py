#!/usr/bin/env python3
"""Matched real-proof A -> B -> C benchmark, with independent fresh-process verification."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]

def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def normalized(data):
    op = data['operation']
    return {'state': op['final_state'], 'output': op['output_u32'],
            'frames': [{key: frame[key] for key in ('request', 'outcome', 'calls')}
                       for frame in op['manifest']['frames']]}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1:
        parser.error('samples and threads must be positive')
    now = datetime.datetime.now(datetime.timezone.utc)
    out = args.output or ROOT / 'artifacts/stf/benchmarks' / now.strftime('continuations-%Y%m%dT%H%M%SZ')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('output directory must be empty; preserve matching proof/kernel artifacts')
    kernels = out / 'kernels'
    kernels.mkdir()
    for name in ('kernel.elf', 'continuation.elf'):
        shutil.copyfile(ROOT / 'artifacts/stf' / name, kernels / name)
    binary = ROOT / 'target/release/continuation-comparison'
    files = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).split(b'\0')
    source = hashlib.sha256()
    for name in sorted(set(files)):
        if name and (ROOT / os.fsdecode(name)).is_file():
            source.update(name + b'\0')
            source.update((ROOT / os.fsdecode(name)).read_bytes())
    patch = subprocess.check_output(['git', 'diff', 'HEAD', '--binary'], cwd=ROOT)
    (out / 'source.patch').write_bytes(patch)
    metadata = {'source_files_sha256': source.hexdigest(), 'source_commit': command('git', 'rev-parse', 'HEAD'),
                'source_diff_sha256': hashlib.sha256(patch).hexdigest(),
                'source_dirty': bool(command('git', 'status', '--porcelain')),
                'driver_platform': platform.platform(), 'driver_architecture': platform.machine(),
                'rustc_host': command('rustc', '-vV').split('host: ')[1].splitlines()[0],
                'benchmark_binary_format': command('file', '-b', str(binary)),
                'logical_cores': os.cpu_count(), 'rustc': command('rustc', '--version'),
                'rayon_num_threads': args.threads, 'samples_per_mode': args.samples,
                'execution': 'sequential fresh processes; prove API excludes constructor/keygen; no concurrent prover',
                'started_utc': now.isoformat(), 'binary_sha256': sha(binary),
                'kernel_sha256': {name: sha(kernels / name) for name in ('kernel.elf', 'continuation.elf')},
                'workload': 'shared-storage A -> B -> C; C reverts; state/output 4; 8 storage and 2 app interruptions; fuel enabled; production 100-bit parameters'}
    try:
        if platform.system() == 'Darwin':
            metadata.update(cpu=command('sysctl', '-n', 'machdep.cpu.brand_string'),
                            memory_bytes=int(command('sysctl', '-n', 'hw.memsize')),
                            physical_cores=int(command('sysctl', '-n', 'hw.physicalcpu')))
    except (OSError, subprocess.CalledProcessError) as error:
        metadata['hardware_probe_error'] = str(error)
    (out / 'environment.json').write_text(json.dumps(metadata, indent=2))
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), RUST_TEST_THREADS='1', RUSTC_WRAPPER='')
    comparisons = []
    for sample in range(args.samples):
        # Alternate order to reduce a consistent thermal/order bias.
        modes = ('whole', 'continuation') if sample % 2 == 0 else ('continuation', 'whole')
        records = {}
        for mode in modes:
            folder = out / f'sample-{sample + 1}' / mode
            folder.mkdir(parents=True)
            for phase in (mode, f'verify-{mode}'):
                print(f'START sample={sample + 1} {phase}', flush=True)
                start = time.perf_counter()
                log = folder / ('verify.log' if phase.startswith('verify') else 'prove.log')
                with log.open('wb') as stream:
                    result = subprocess.run([str(binary), phase, str(kernels), str(folder)],
                                            cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
                if result.returncode:
                    raise RuntimeError(f'{phase} failed: {log.read_text()[-4000:]}')
                path = folder / ('verification.json' if phase.startswith('verify') else 'run.json')
                data = json.loads(path.read_text())
                data['process_wall_ms'] = (time.perf_counter() - start) * 1000
                path.write_text(json.dumps(data, indent=2))
                records[phase] = data
                print(f'DONE sample={sample + 1} {phase}: {data["process_wall_ms"] / 1000:.3f}s wall', flush=True)
        whole, cont = (records[mode] for mode in ('whole', 'continuation'))
        assert normalized(whole) == normalized(cont), 'requests, outcomes, fuel or final state differ'
        assert whole['operation']['exec_calls'] == cont['operation']['exec_calls'] == 10
        assert whole['operation']['manifest']['frames'][2]['outcome']['exit_code'] == -1
        comparisons.append(records)
    summary = {}
    for mode in ('whole', 'continuation'):
        rows = [sample[mode] for sample in comparisons]
        verifications = [sample[f'verify-{mode}'] for sample in comparisons]
        summary[mode] = {'prove_api_s': [row['operation']['prove_api_ms'] / 1000 for row in rows],
                         'median_prove_api_s': statistics.median(row['operation']['prove_api_ms'] / 1000 for row in rows),
                         'median_verify_api_s': statistics.median(row['operation']['verify_api_ms'] / 1000 for row in verifications),
                         'receipt_bytes': [row['operation']['receipt_bytes'] for row in rows],
                         'median_setup_s': statistics.median(row['setup_ms'] / 1000 for row in rows)}
    summary['continuation_vs_whole_ratio'] = summary['continuation']['median_prove_api_s'] / summary['whole']['median_prove_api_s']
    (out / 'comparison.json').write_text(json.dumps({'environment': metadata, 'same_requests_calls_outcomes_fuel_and_final_state': True, 'summary': summary, 'samples': comparisons}, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Artifacts: {out}', flush=True)

if __name__ == '__main__':
    main()
