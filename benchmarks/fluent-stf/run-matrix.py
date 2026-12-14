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

BACKENDS = ['interruptions', 'rv32', 'sp1', 'rwasm']
CASES = ['empty', 'transfer-10', 'nested-abc', 'rwasm-storage', 'fluent-block']


def now():
    return datetime.datetime.utcnow().isoformat() + 'Z'


def statement(case):
    fixture = common.fixture_dir(case)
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
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    if 'sp1' in args.backends and (not args.sp1_binary or not args.sp1_elf):
        parser.error('SP1 requires explicit --sp1-binary and --sp1-elf')
    common.prepare_sources()
    root = common.ROOT
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    assets = {}
    if any(backend in args.backends for backend in ['rv32', 'rwasm']):
        assets['general-host'] = root / 'target/release/prove-general-stf'
    if 'rv32' in args.backends:
        assets['general-rv32-elf'] = root / 'artifacts/fluent-stf/general-stf.elf'
    if 'rwasm' in args.backends:
        assets['general-wasm'] = root / 'artifacts/fluent-stf/general-stf.wasm'
    if 'interruptions' in args.backends:
        assets['native-host'] = root / 'target/release/prove-native-stf'
        assets['native-elf'] = root / 'artifacts/fluent-stf/native-stf.elf'
    if args.sp1_binary:
        assets['sp1-host'] = args.sp1_binary.resolve()
        assets['sp1-elf'] = args.sp1_elf.resolve()
    hashes = {key: common.sha(path) for key, path in assets.items()}
    fingerprint = common.fingerprint()
    summary_path = output / 'summary.json'
    if args.resume:
        summary = json.loads(summary_path.read_text())
        if summary['asset_sha256'] != hashes or summary['source_fingerprint_sha256'] != fingerprint['source_fingerprint_sha256']:
            raise RuntimeError('source or binary changed since the recorded run')
    else:
        (output / 'code').mkdir()
        for key, path in assets.items():
            shutil.copy2(path, output / 'code' / key)
        summary = {'scope': 'full-core-fluent-stf', 'started_utc': now(), 'threads': args.threads,
                   'machine': platform.platform(), 'revision': common.revision(root),
                   'fluentbase_revision': common.FLUENTBASE_REV, 'stf_revision': common.STF_REV,
                   'asset_sha256': hashes, 'rows': []}
        summary.update(fingerprint)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), TOKIO_WORKER_THREADS=str(args.threads),
               SP1_WORKER_NUM_CORE_WORKERS='1', SP1_WORKER_NUM_RECURSION_PROVER_WORKERS='1',
               SP1_WORKER_NUM_RECURSION_EXECUTOR_WORKERS='1', SP1_WORKER_NUM_SPLICING_WORKERS='1')

    def save():
        summary_path.write_text(json.dumps(summary, indent=2) + '\n')

    def invoke(backend, mode, case, directory):
        if backend == 'sp1':
            command = [str(assets['sp1-host']), '--fixture', str(common.fixture_dir(case)),
                       '--elf', str(assets['sp1-elf']), '--mode', mode,
                       '--output', str(directory / (mode + '.json'))]
            if mode != 'execute':
                command += ['--proof', str(directory / 'stf.proof')]
        else:
            command = [str(assets['native-host'] if backend == 'interruptions' else assets['general-host'])]
            if backend != 'interruptions':
                command += [backend]
            command += [mode, str(common.fixture_dir(case)), str(directory)]
        started = time.monotonic()
        with (directory / (mode + '.log')).open('x') as log:
            common.command(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads((directory / (mode + '.json')).read_text())
        result['process_wall_ms'] = (time.monotonic() - started) * 1000
        expected, digest = statement(case)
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
