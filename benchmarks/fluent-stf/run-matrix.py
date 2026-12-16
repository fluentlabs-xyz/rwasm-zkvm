#!/usr/bin/env python3
"""Sequential CPU proofs of identical full Fluent blocks, with fresh verification.

Build first with make -C benchmarks/fluent-stf build-general. No automatic builds,
network prover, mock receipt, interpreter fallback or reused timing is permitted.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import run as common

BACKENDS = ['interruptions', 'rv32', 'interruptions-field', 'rv32-field', 'sp1', 'rwasm', 'rwasm-field', 'rwasm-specialized']
CASES = ['empty', 'transfer-10', 'nested-abc', 'rwasm-storage', 'evm-block', 'fluent-block']


def now():
    return datetime.datetime.utcnow().isoformat() + 'Z'


def statement(case, fixture):
    expected = json.loads((fixture / 'expected.json').read_text())
    if common.sha(fixture / 'input.bin') != expected['input_sha256']:
        raise RuntimeError('fixture input checksum differs')
    prefix = b''.join(bytes.fromhex(expected[key][2:]) for key in
                      ['parent_hash', 'block_hash', 'withdrawal_hash', 'deposit_hash'])
    return expected, hashlib.sha256(prefix).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--backends', nargs='+', choices=BACKENDS, default=BACKENDS)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sp1-binary', type=Path)
    parser.add_argument('--sp1-elf', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--witness-format', choices=['legacy', 'raw'], default='legacy')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    if 'sp1' in args.backends and (not args.sp1_binary or not args.sp1_elf):
        parser.error('SP1 requires explicit --sp1-binary and --sp1-elf')
    common.prepare_sources()
    root = common.ROOT
    fixtures = {}
    for case in args.cases:
        legacy = common.fixture_dir(case)
        if args.witness_format == 'legacy':
            fixtures[case] = legacy
            continue
        raw = root / 'artifacts/fluent-stf/fixtures-raw-v1' / (case + '-' + common.sha(legacy / 'input.bin')[:12])
        if not raw.exists():
            common.command([str(root / 'target/release/convert-stf-witness'), str(legacy), str(raw)])
        provenance = json.loads((raw / 'witness-source.json').read_text())
        if provenance['legacy_input_sha256'] != common.sha(legacy / 'input.bin'):
            raise RuntimeError('raw fixture was converted from different legacy input')
        before = json.loads((legacy / 'expected.json').read_text())
        after = json.loads((raw / 'expected.json').read_text())
        if {k:v for k,v in before.items() if k != 'input_sha256'} != {k:v for k,v in after.items() if k != 'input_sha256'}:
            raise RuntimeError('raw fixture changed the expected block result')
        fixtures[case] = raw
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    assets = {}
    if any(backend in args.backends for backend in ['rv32', 'rv32-field', 'rwasm', 'rwasm-field', 'rwasm-specialized']):
        assets['general-host'] = root / 'target/release/prove-general-stf'
    if 'rv32' in args.backends:
        assets['general-rv32-elf'] = root / 'artifacts/fluent-stf/general-stf.elf'
    if 'rv32-field' in args.backends:
        assets['general-rv32-field-elf'] = root / 'artifacts/fluent-stf/general-stf-field.elf'
    if any(b in args.backends for b in ['rwasm', 'rwasm-specialized']):
        assets['general-wasm'] = root / 'artifacts/fluent-stf/general-stf.wasm'
    if 'rwasm-field' in args.backends:
        assets['general-wasm-field'] = root / 'artifacts/fluent-stf/general-stf-field.wasm'
    if any(b.startswith('interruptions') for b in args.backends):
        assets['native-host'] = root / 'target/release/prove-native-stf'
        assets['native-elf'] = root / 'artifacts/fluent-stf/native-stf.elf'
    if 'interruptions-field' in args.backends:
        assets['native-field-elf'] = root / 'artifacts/fluent-stf/native-stf-field.elf'
    if args.sp1_binary:
        assets['sp1-host'] = args.sp1_binary.resolve()
        assets['sp1-elf'] = args.sp1_elf.resolve()
    hashes = {key: common.sha(path) for key, path in assets.items()}
    fingerprint = common.fingerprint()
    summary_path = output / 'summary.json'
    if args.resume:
        summary = json.loads(summary_path.read_text())
        if summary.get('witness_format', 'legacy') != args.witness_format or summary['asset_sha256'] != hashes or summary['source_fingerprint_sha256'] != fingerprint['source_fingerprint_sha256']:
            raise RuntimeError('source or binary changed since the recorded run')
    else:
        (output / 'code').mkdir()
        for key, path in assets.items():
            shutil.copy2(path, output / 'code' / key)
        summary = {'scope': 'full-core-fluent-stf', 'witness_format': args.witness_format, 'legacy_input_sha256': {case: common.sha(common.fixture_dir(case) / 'input.bin') for case in args.cases}, 'started_utc': now(), 'threads': args.threads,
                   'machine': platform.platform(), 'revision': common.revision(root),
                   'fluentbase_revision': common.FLUENTBASE_REV, 'stf_revision': common.STF_REV,
                   'asset_sha256': hashes,
                   'conditions': {
                       'cpu_only': True, 'rayon_threads': args.threads,
                       'sequential': True, 'proof_kind': 'compressed',
                       'timing_boundary': 'proving call excluding build, discovery, executable preparation, keygen and verification',
                       'openvm_trace_height': 24,
                       'openvm_parameter_constructor': 'app_params_with_100_bits_security',
                       'algorithm_aligned_openvm_rows': ['rwasm-field', 'rv32-field', 'interruptions-field'],
                       'full_ecc_openvm_rows': ['rwasm', 'rv32', 'interruptions', 'rwasm-specialized'],
                       'specialized_stf_rows': ['rwasm-specialized'],
                       'sqrt_backends': {'rwasm-specialized': 'OpenVM constrained sqrt hints with canonical even roots', 'rwasm': 'OpenVM constrained sqrt hints with canonical even roots', 'rv32': 'OpenVM constrained sqrt hints', 'interruptions': 'OpenVM constrained sqrt hints'},
                       'signature_acceleration': {
                           'interruptions-field': 'RustCrypto recovery with OpenVM coordinate-field multiplication',
                           'rv32-field': 'RustCrypto recovery with OpenVM coordinate-field multiplication',
                           'interruptions': 'OpenVM secp256k1 ECC and coordinate/scalar fields',
                           'rv32': 'OpenVM secp256k1 ECC and coordinate/scalar fields',
                           'rwasm-field': 'OpenVM secp256k1 coordinate-field multiplication via canonical import',
                           'rwasm': 'OpenVM secp256k1 ECC and coordinate/scalar fields via Wasm ABI',
                           'rwasm-specialized': 'OpenVM secp256k1 ECC and coordinate/scalar fields via Wasm ABI',
                           'sp1': 'existing pinned SP1 crypto patches',
                       },
                       'security_profiles_identical': 'sp1' not in args.backends,
                       'program_commitment': 'cold program commitment inside sdk.prove is included',
                   }, 'rows': []}
        summary.update(fingerprint)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), TOKIO_WORKER_THREADS=str(args.threads),
               SP1_WORKER_NUM_CORE_WORKERS='1', SP1_WORKER_NUM_RECURSION_PROVER_WORKERS='1',
               SP1_WORKER_NUM_RECURSION_EXECUTOR_WORKERS='1', SP1_WORKER_NUM_SPLICING_WORKERS='1')

    def save():
        summary_path.write_text(json.dumps(summary, indent=2) + '\n')

    def invoke(backend, mode, case, directory):
        if backend == 'sp1':
            command = [str(assets['sp1-host']), '--fixture', str(fixtures[case]),
                       '--elf', str(assets['sp1-elf']), '--mode', mode,
                       '--output', str(directory / (mode + '.json'))]
            if mode != 'execute':
                command += ['--proof', str(directory / 'stf.proof')]
        else:
            command = [str(assets['native-host'] if backend.startswith('interruptions') else assets['general-host'])]
            if not backend.startswith('interruptions'):
                command += [backend]
            command += [mode, str(fixtures[case]), str(directory)]
            if backend == 'interruptions-field':
                command += ['--field-signatures']
        started = time.monotonic()
        with (directory / (mode + '.log')).open('x') as log:
            common.command(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads((directory / (mode + '.json')).read_text())
        result['process_wall_ms'] = (time.monotonic() - started) * 1000
        expected, digest = statement(case, fixtures[case])
        if result['input_sha256'] != expected['input_sha256']:
            raise RuntimeError('backend proved a different fixture')
        if backend == 'sp1':
            if hashlib.sha256(bytes.fromhex(result['public_values'])).hexdigest() != digest:
                raise RuntimeError('SP1 public prefix differs')
            if mode != 'execute' and not result.get('proof_verified'):
                raise RuntimeError('SP1 proof was not verified')
        else:
            if result['proof_digest'] != digest:
                raise RuntimeError('OpenVM public prefix differs')
            if mode != 'execute' and not result.get('verified'):
                raise RuntimeError('OpenVM proof was not verified')
        if backend != 'sp1' and result.get('openvm_trace_height') != 24:
            raise RuntimeError('OpenVM backend used a different trace profile')
        if result['proof_generated'] != (mode == 'prove'):
            raise RuntimeError('wrong proving mode')
        result['prefix_sha256'] = digest
        return result

    for backend in args.backends:
        for case in args.cases:
            existing = next((row for row in summary['rows'] if row['backend'] == backend and row['fixture'] == case), None)
            if existing:
                if existing['status'] != 'verified':
                    raise RuntimeError('incomplete cell requires inspection, not silent remeasurement')
                continue
            directory = output / (backend + '-' + case)
            directory.mkdir()
            row = {'backend': backend, 'fixture': case, 'status': 'running', 'started_utc': now()}
            summary['rows'].append(row)
            save()
            try:
                for mode in ['execute', 'prove', 'verify']:
                    print(json.dumps({'backend': backend, 'fixture': case, 'phase': mode, 'utc': now()}), flush=True)
                    row[mode] = invoke(backend, mode, case, directory)
                    save()
                row['status'] = 'verified'
                row['finished_utc'] = now()
                print(json.dumps({'backend': backend, 'fixture': case, 'proving_ms': row['prove']['proving_ms'],
                                  'fresh_verify_ms': row['verify']['verification_ms']}), flush=True)
                save()
            except BaseException as error:
                row['status'] = 'failed'
                row['error'] = str(error)
                row['finished_utc'] = now()
                save()
                raise
    summary['finished_utc'] = now()
    save()


if __name__ == '__main__':
    main()
