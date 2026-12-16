#!/usr/bin/env python3
"""Fresh-process execution comparison of the exact offline Fluent block fixtures.

This produces NO block proof. Both root executors are ordinary native Rust; the
native-app row executes admitted application code as lowered OpenVM instructions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
FLUENTBASE_REV = 'cfea1af463bb9047fb0058295c514384b284da8c'
STF_REV = '4eec479539746f26bf540f6a3a5024e3db48a63b'
CASES = ['empty', 'transfer-1', 'transfer-10', 'transfer-100',
         'storage-write', 'storage-revert', 'nested-abc', 'rwasm-storage', 'evm-block', 'fluent-block']


def command(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def revision(path):
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    paths = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard',
                                    'crates/crypto-abi', 'crates/zkvm', 'crates/stf', 'crates/stf-types', 'benchmarks/fluent-stf',
                                    'vendor/openvm-circuit', 'vendor/openvm-recursion-circuit',
                                    'Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml'], cwd=ROOT, text=True).splitlines()
    hashes = {name: sha(ROOT / name) for name in sorted(set(paths))
              if name.endswith(('.rs', '.toml', '.lock', '.py'))}
    return {'source_files_sha256': hashes,
            'source_fingerprint_sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def fixture_dir(case):
    if case in ['evm-block', 'fluent-block']:
        return ROOT / 'benchmarks/fluent-stf/fixtures' / case
    return ROOT.parent / 'fluent-stf-sp1/fixtures/stf' / case


def prepare_sources():
    stf = ROOT.parent / 'fluent-stf-sp1'
    if revision(stf) != STF_REV:
        raise RuntimeError('the sibling fluent-stf-sp1 checkout must be at ' + STF_REV)
    source = ROOT / 'artifacts/fluent-stf/fluentbase'
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        command(['git', 'clone', '--no-checkout', 'https://github.com/fluentlabs-xyz/fluentbase.git', str(source)])
        command(['git', '-C', str(source), 'checkout', '--detach', FLUENTBASE_REV])
    if revision(source) != FLUENTBASE_REV:
        raise RuntimeError('Fluentbase source revision does not match the admitted benchmark revision')
    for checkout in [stf, source]:
        command(['git', '-C', str(checkout), 'diff', '--quiet', 'HEAD', '--'])
    return stf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-build', action='store_true')
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1:
        parser.error('samples and threads must be positive')
    stf = prepare_sources()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, RUSTC_WRAPPER='', CARGO_BUILD_JOBS='6',
               CARGO_TARGET_DIR=str(ROOT / 'target'), RAYON_NUM_THREADS=str(args.threads))
    if not args.skip_build:
        with (output / 'build.log').open('w') as log:
            command(['cargo', '+stable', 'build', '--release', '--locked', '--offline',
                     '--manifest-path', str(ROOT / 'benchmarks/fluent-stf/host/Cargo.toml')],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    for case in args.cases:
        samples = {backend: [] for backend in ['canonical', 'native']}
        for sample in range(args.samples):
            for backend in samples:
                stem = f'{case}-{sample}-{backend}'
                report = output / (stem + '.json')
                started = time.monotonic()
                with (output / (stem + '.log')).open('w') as log:
                    command([str(ROOT / 'target/release/fluent-openvm-stf-bench'), backend,
                             str(fixture_dir(case)), str(report)],
                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                data = json.loads(report.read_text())
                data['process_wall_ms'] = (time.monotonic() - started) * 1000
                report.write_text(json.dumps(data, indent=2) + '\n')
                assert data['expected_output_matches'] and not data['proof_generated']
                samples[backend].append(data)
        assert len({x['public_values'] for xs in samples.values() for x in xs}) == 1
        row = {'fixture': case, 'input_sha256': samples['native'][0]['input_sha256'],
               'canonical_execution_ms': statistics.median(x['execution_ms'] for x in samples['canonical']),
               'native_app_execution_ms': statistics.median(x['execution_ms'] for x in samples['native']),
               'native_invocations': samples['native'][0]['native_invocations'],
               'interruptions': samples['native'][0]['native_interruptions'],
               'resumptions': samples['native'][0]['native_resumptions']}
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {'scope': 'full-core-fluent-stf-execution-only', 'proof_generated': False,
               'host_root': 'ordinary native Rust in both rows',
               'native_apps': 'OpenVM RV32 lowering; native context switch/resume; no rWasm interpretation',
               'samples': args.samples, 'threads': args.threads, 'machine': platform.platform(),
               'revision': revision(ROOT), 'fluentbase_revision': FLUENTBASE_REV,
               'stf_revision': STF_REV,
               'host_lock_sha256': sha(ROOT / 'benchmarks/fluent-stf/host/Cargo.lock'),
               'root_lock_sha256': sha(ROOT / 'Cargo.lock'), 'rows': rows}
    summary.update(fingerprint())
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
