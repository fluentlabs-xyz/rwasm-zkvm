#!/usr/bin/env python3
"""Matched A -> B -> C: native context switches and one interpreter on rWasm/OpenVM/SP1."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--software-control', action='store_true', help='also measure native software SHA')
    parser.add_argument('--sp1-binary', type=Path, default=ROOT/'benchmarks/stf-emulation/sp1/host/target/release/stf-sp1-emulation-host')
    args = parser.parse_args()
    assert args.threads > 0 and args.samples > 0
    stamp = datetime.datetime.now(datetime.timezone.utc)
    out = (args.output or ROOT/'artifacts/stf-emulation'/stamp.strftime('interpreters-%Y%m%dT%H%M%SZ')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), 'output directory must be empty'
    binaries = {'native': ROOT/'target/release/block-example', 'rwasm-over-rwasm': ROOT/'target/release/stf-rwasm-emulation-host', 'openvm-rv32': ROOT/'target/release/stf-openvm-emulation-host', 'sp1-rv32': args.sp1_binary.resolve()}
    sources = {'native': ROOT/'artifacts/stf/unified.elf', 'rwasm-over-rwasm': ROOT/'artifacts/stf-emulation/emulation.wasm', 'sp1-rv32': ROOT/'artifacts/stf-emulation/emulation-rv32.elf', 'openvm-rv32': ROOT/'artifacts/stf-emulation/emulation-openvm-rv32.elf'}
    if args.software_control:
        sources['native-software'] = ROOT/'artifacts/stf/unified-software.elf'
    guests = {name: out/(name+source.suffix) for name, source in sources.items()}
    for name, source in sources.items():
        shutil.copyfile(source, guests[name])
    fixture = ROOT/'artifacts/stf-emulation/fixture'
    shutil.copytree(fixture, out/'fixture')
    expected = read(fixture/'expected.json')
    command = lambda *argv: subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    (out/'source.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD', '--binary'], cwd=ROOT))
    names = sorted(set(n for n in subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).split(b'\0') if n))
    fingerprint = hashlib.sha256()
    with tarfile.open(out/'source.tar.gz', 'w:gz') as archive:
        for name in names:
            path = ROOT/os.fsdecode(name)
            if path.is_file():
                fingerprint.update(name+b'\0')
                fingerprint.update(path.read_bytes())
                archive.add(path, arcname=os.fsdecode(name), recursive=False)
    environment = {'started_utc': stamp.isoformat(), 'source_commit': command('git', 'rev-parse', 'HEAD'),
                   'source_files_sha256': fingerprint.hexdigest(), 'source_patch_sha256': sha(out/'source.patch'),
                   'source_archive_sha256': sha(out/'source.tar.gz'), 'threads': args.threads, 'samples_per_profile': args.samples,
                   'device': 'CPU', 'rustc': command('rustc', '-vV'), 'timing': 'sequential fresh processes, full compressed proving plus verification; setup/keygen and execution diagnostics separate',
                   'binaries': {name: {'sha256': sha(path), 'format': command('file', '-b', str(path))} for name, path in binaries.items()},
                   'guests': {name: {'sha256': sha(path), 'filename': path.name} for name, path in guests.items()},
                   'canonical_programs': read(fixture/'programs.json')}
    (out/'environment.json').write_text(json.dumps(environment, indent=2)+'\n')
    env = dict(os.environ, RUSTC_WRAPPER='', RAYON_NUM_THREADS=str(args.threads))
    env.pop('SP1_DEV_MODE', None)
    env.pop('SP1_MOCK', None)
    walls = {}

    def run(label, argv, must_fail=False):
        print('START '+label, flush=True)
        start = time.perf_counter()
        with (out/(label+'.log')).open('wb') as log:
            result = subprocess.run([str(a) for a in argv], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        walls[label] = time.perf_counter()-start
        if (result.returncode == 0) == must_fail:
            raise RuntimeError(label+': '+(out/(label+'.log')).read_text()[-4000:])
        print(f'DONE {label}: {walls[label]:.3f}s wall', flush=True)

    def argv(name, mode, folder):
        if name.startswith('native'):
            extra = ['--software-sha256'] if name == 'native-software' else []
            return [binaries['native'], mode, guests[name], folder, 1, *extra]
        return [binaries[name], mode, guests[name], folder]

    def check_native(folder, report):
        inp = read(folder/'input.json')
        assert inp['policy'] == expected['policy']
        assert len(inp['transactions']) == 1
        tx = inp['transactions'][0]
        assert tx['transaction']['request'] == expected['request'] and tx['transaction']['context'] == expected['context']
        assert tx['transaction']['id'] == expected['transaction']
        assert [{k: f[k] for k in ('request', 'calls', 'outcome')} for f in tx['frames']] == expected['frames']
        assert report['statement']['initial_state'] == expected['initial_state'] and report['statement']['final_state'] == expected['final_state']
        assert report['statement']['outcomes'] == [expected['outcome']]
        assert read(folder/'snapshot.json') == expected['snapshot']

    runs, diagnostics = [], {}
    order = ['native', 'rwasm-over-rwasm', 'sp1-rv32', 'openvm-rv32']
    if args.software_control:
        order.append('native-software')
    prefixes = {'rwasm-over-rwasm': 'rwasm-', 'openvm-rv32': 'openvm-rv32-', 'sp1-rv32': 'sp1-'}
    for sample in range(args.samples):
        for name in order:
            folder = out/f'{name}-{sample}'
            folder.mkdir()
            if not name.startswith('native'):
                for filename in ('input.json', 'expected.json'):
                    shutil.copyfile(fixture/filename, folder/filename)
            if sample == 0:
                run(name+'-execute', argv(name, 'execute', folder))
                if name.startswith('native'):
                    check_native(folder, read(folder/'execute.json'))
                    segments = read(folder/'segments.json')
                    diagnostics[name] = {'instructions': sum(s['num_insns'] for s in segments), 'physical_segments': len(segments)}
                else:
                    prefix = prefixes[name]+('execution' if name == 'sp1-rv32' else 'execute')
                    execution = read(folder/(prefix+'.json'))
                    assert execution['digest'] == list(expected_digest)
                    diagnostics[name] = execution
            for mode in ('prove', 'verify'):
                run(f'{name}-{sample}-{mode}', argv(name, mode, folder))
            prefix = '' if name.startswith('native') else prefixes[name]
            proving, verifying = read(folder/(prefix+'prove.json')), read(folder/(prefix+'verify.json'))
            if name.startswith('native'):
                assert proving['verified'] and verifying['verified'] and proving['statement'] == verifying['statement']
                check_native(folder, proving)
            else:
                assert proving['verified'] and verifying['verified'] and proving['digest'] == verifying['digest'] == list(expected_digest)
            runs.append({'profile': name, 'sample': sample, 'proving': proving, 'fresh_verification': verifying})
            (out/'comparison.json').write_text(json.dumps({'environment': environment, 'runs': runs, 'diagnostics': diagnostics,
                'complete_normalized_traces_match': True, 'process_wall_s': walls}, indent=2)+'\n')
    # Coherent changed expectations must fail cryptographic verification, and receipt
    # parsers must reject extra or changed proof bytes. Apply to all three interpreter VMs.
    for name in ('rwasm-over-rwasm', 'sp1-rv32', 'openvm-rv32'):
        source = out/f'{name}-0'
        proof_name = prefixes[name][:-1]+'.proof'
        for case in ('transaction', 'caller', 'trailing', 'proof-byte'):
            folder = out/'rejections'/name/case
            folder.mkdir(parents=True)
            for filename in ('input.json', 'expected.json', proof_name):
                shutil.copyfile(source/filename, folder/filename)
            if case in ('trailing', 'proof-byte'):
                data = bytearray((folder/proof_name).read_bytes())
                if case == 'trailing': data.append(0)
                else: data[len(data)//2] ^= 1
                (folder/proof_name).write_bytes(data)
            else:
                for filename in ('input.json', 'expected.json'):
                    value = read(folder/filename)
                    if case == 'transaction': value['transaction'][0] ^= 1
                    else: value['context']['caller'][0] ^= 1
                    (folder/filename).write_text(json.dumps(value))
            run(name+'-reject-'+case, argv(name, 'verify', folder), must_fail=True)
    result = {'environment': environment, 'runs': runs, 'diagnostics': diagnostics, 'complete_normalized_traces_match': True,
              'interpreter_rejection_checks_passed': 12, 'process_wall_s': walls}
    (out/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    (out/'sha256sums.json').write_text(json.dumps({str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'sha256sums.json'}, indent=2)+'\n')
    print(out, flush=True)


if __name__ == '__main__':
    # The fixture's digest is produced by actual canonical execution during preparation.
    expected_digest = (ROOT/'artifacts/stf-emulation/fixture/expected.digest').read_bytes()
    main()
