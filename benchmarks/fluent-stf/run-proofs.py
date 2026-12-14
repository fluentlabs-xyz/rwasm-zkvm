#!/usr/bin/env python3
"""Full-block OpenVM execution/proofs, with native application execution and context switches."""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
import run as common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--cases', nargs='+', choices=common.CASES, default=common.CASES)
    parser.add_argument('--proof-cases', nargs='*', choices=common.CASES,
                        default=['empty', 'transfer-10', 'nested-abc', 'rwasm-storage'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--phase', choices=['all', 'execute', 'prove'], default='all')
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1:
        parser.error('samples and threads must be positive')
    root = common.ROOT
    stf = common.prepare_sources()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.phase == 'prove')
    env = dict(os.environ, RUSTC_WRAPPER='', CARGO_BUILD_JOBS='6',
               CARGO_TARGET_DIR=str(root / 'target'), CARGO_NET_OFFLINE='true', RAYON_NUM_THREADS=str(args.threads))
    if not args.skip_build:
        for name, command in [
            ('host-build', ['cargo', '+stable', 'build', '--release', '--locked', '--offline',
                            '--manifest-path', str(root / 'benchmarks/fluent-stf/host/Cargo.toml'), '--bins']),
            ('guest-build', [str(root / 'target/release/build-native-stf')]),
        ]:
            with (output / (name + '.log')).open('w') as log:
                common.command(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    binary = root / 'target/release/prove-native-stf'
    def invoke(mode, case, directory, label):
        start = time.monotonic()
        with (output / (label + '.log')).open('w') as log:
            common.command([str(binary), mode, str(stf / 'fixtures/stf' / case), str(directory)],
                           cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads((directory / (mode + '.json')).read_text())
        result['process_wall_ms'] = (time.monotonic() - start) * 1000
        return result
    if args.phase == 'prove':
        summary = json.loads((output / 'summary.json').read_text())
        assert summary['elf_sha256'] == common.sha(root / 'artifacts/fluent-stf/native-stf.elf')
        rows = summary['rows']
    else:
        summary = {'scope': 'full-core-fluent-stf', 'samples': args.samples, 'threads': args.threads,
                   'machine': platform.platform(), 'revision': common.revision(root),
                   'fluentbase_revision': common.FLUENTBASE_REV, 'stf_revision': common.STF_REV,
                   'elf_sha256': common.sha(root / 'artifacts/fluent-stf/native-stf.elf'),
                   'host_lock_sha256': common.sha(root / 'benchmarks/fluent-stf/host/Cargo.lock'),
                   'guest_lock_sha256': common.sha(root / 'benchmarks/fluent-stf/guest/Cargo.lock')}
        summary.update(common.fingerprint())
        rows = []
        for case in args.cases:
            samples = [invoke('execute', case, output / (case + '-execute-' + str(i)),
                              case + '-execute-' + str(i)) for i in range(args.samples)]
            assert all(x['proof_digest'] == samples[0]['proof_digest'] and
                       x['instructions'] == samples[0]['instructions'] and not x['proof_generated'] for x in samples)
            row = {key: samples[0][key] for key in ['fixture', 'input_sha256', 'proof_digest',
                                                   'instructions', 'segments', 'bridge_calls', 'linked_instructions']}
            row['execution_ms'] = statistics.median(x['execution_ms'] for x in samples)
            row['preparation_ms'] = statistics.median(x['preparation_ms'] for x in samples)
            row['execution_samples'] = samples
            rows.append(row)
            print(json.dumps({key: value for key, value in row.items() if key != 'execution_samples'}), flush=True)
        summary['rows'] = rows
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if args.phase != 'execute':
        for row in rows:
            case = row['fixture']
            if case not in args.proof_cases:
                continue
            directory = output / (case + '-proof')
            proof = invoke('prove', case, directory, case + '-proof')
            verified = invoke('verify', case, directory, case + '-fresh-verify')
            assert proof['verified'] and verified['verified'] and proof['proof_digest'] == row['proof_digest']
            row['proof'] = proof
            row['fresh_verification'] = verified
            (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
            print(json.dumps({'fixture': case, 'proving_ms': proof['proving_ms'],
                              'fresh_verification_ms': verified['verification_ms']}), flush=True)


if __name__ == '__main__':
    main()
