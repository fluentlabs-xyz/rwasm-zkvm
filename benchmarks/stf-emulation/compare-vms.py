#!/usr/bin/env python3
"""Matched A -> B -> C: native switches, rWasm interpreters and powdr-wasm with wasmi."""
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
    parser.add_argument('--execute-only', action='store_true', help='check execution/size without generating proofs')
    parser.add_argument('--resume', action='store_true', help='preserve verified samples and finish an interrupted run')
    parser.add_argument('--fixture', type=Path, default=ROOT/'artifacts/stf-emulation/fixture')
    parser.add_argument('--wasmi-fixture', type=Path, default=ROOT/'artifacts/stf-emulation/fixture-wasmi')
    parser.add_argument('--guest-dir', type=Path, default=ROOT/'artifacts/stf-emulation')
    parser.add_argument('--software-control', action='store_true', help='also measure native software SHA')
    parser.add_argument('--sp1-binary', type=Path, default=ROOT/'benchmarks/stf-emulation/sp1/host/target/release/stf-sp1-emulation-host')
    parser.add_argument('--powdr-binary', type=Path, default=ROOT/'artifacts/stf-emulation/powdr/powdr-wasm')
    parser.add_argument('--skip-powdr', action='store_true', help='run the previous four architectures only')
    parser.add_argument('--powdr-rwasm-control', action='store_true', help='also run the canonical rWasm interpreter on powdr')
    args = parser.parse_args()
    if args.execute_only:
        args.samples = 1
    assert args.threads > 0 and args.samples > 0
    stamp = datetime.datetime.now(datetime.timezone.utc)
    out = (args.output or ROOT/'artifacts/stf-emulation'/stamp.strftime('interpreters-%Y%m%dT%H%M%SZ')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    resuming = args.resume and (out/'environment.json').exists()
    assert resuming or not any(out.iterdir()), 'output directory must be empty (or use --resume)'
    old_environment = read(out/'environment.json') if resuming else None
    generation = len(old_environment.get('resumes', [])) + 1 if resuming else 0
    tag = f'resume-{generation}-' if resuming else ''
    def copy_tree(source, target):
        if target.exists():
            for path in source.rglob('*'):
                if path.is_file():
                    assert (target/path.relative_to(source)).read_bytes() == path.read_bytes(), 'resume inputs changed'
        else:
            shutil.copytree(source, target)
    binaries = {'native': ROOT/'target/release/block-example', 'rwasm-over-rwasm': ROOT/'target/release/stf-rwasm-emulation-host', 'openvm-rv32': ROOT/'target/release/stf-openvm-emulation-host', 'sp1-rv32': args.sp1_binary.resolve()}
    sources = {'native': ROOT/'artifacts/stf/unified.elf', 'rwasm-over-rwasm': args.guest_dir/'emulation.wasm', 'sp1-rv32': args.guest_dir/'emulation-rv32.elf', 'openvm-rv32': args.guest_dir/'emulation-openvm-rv32.elf'}
    if not args.skip_powdr:
        binaries['powdr-wasm'] = args.powdr_binary.resolve()
        sources['powdr-wasm'] = args.guest_dir/'emulation-wasmi.wasm'
        if args.powdr_rwasm_control:
            binaries['powdr-rwasm-control'] = binaries['powdr-wasm']
            sources['powdr-rwasm-control'] = args.guest_dir/'emulation-powdr.wasm'
    if args.software_control:
        sources['native-software'] = ROOT/'artifacts/stf/unified-software.elf'
    guests = {name: out/(name+source.suffix) for name, source in sources.items()}
    for name, source in sources.items():
        if resuming:
            assert sha(source) == sha(guests[name]), 'resume executable changed'
        else:
            shutil.copyfile(source, guests[name])
    fixture = args.fixture.resolve()
    copy_tree(fixture, out/'fixture')
    expected = read(fixture/'expected.json')
    workload = read(fixture/'workload.json') if (fixture/'workload.json').exists() else None
    fixture_dirs = {name: fixture for name in sources}
    if not args.skip_powdr:
        wasmi_fixture = args.wasmi_fixture.resolve()
        fixture_dirs['powdr-wasm'] = wasmi_fixture
        copy_tree(wasmi_fixture, out/'wasmi-fixture')
        def application_projection(value):
            if isinstance(value, dict):
                return {k: application_projection(v) for k, v in value.items() if k not in ('fuel_limit', 'fuel_consumed', 'fuel_remaining')}
            if isinstance(value, list):
                return [application_projection(v) for v in value]
            return value
        assert application_projection(read(wasmi_fixture/'expected.json')) == application_projection(expected)
    expected_digests = {name: list((path/'expected.digest').read_bytes()) for name, path in fixture_dirs.items()}
    command = lambda *argv: subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    (out/(tag+'source.patch')).write_bytes(subprocess.check_output(['git', 'diff', 'HEAD', '--binary'], cwd=ROOT))
    names = sorted(set(n for n in subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).split(b'\0') if n))
    fingerprint = hashlib.sha256()
    with tarfile.open(out/(tag+'source.tar.gz'), 'w:gz') as archive:
        for name in names:
            path = ROOT/os.fsdecode(name)
            if path.is_file():
                fingerprint.update(name+b'\0')
                fingerprint.update(path.read_bytes())
                archive.add(path, arcname=os.fsdecode(name), recursive=False)
    environment = {'started_utc': stamp.isoformat(), 'source_commit': command('git', 'rev-parse', 'HEAD'),
                   'source_files_sha256': fingerprint.hexdigest(), 'source_patch_sha256': sha(out/(tag+'source.patch')),
                   'source_archive_sha256': sha(out/(tag+'source.tar.gz')), 'threads': args.threads, 'samples_per_profile': args.samples,
                   'device': 'CPU', 'rustc': command('rustc', '-vV'), 'timing': 'sequential fresh processes, full compressed proving plus verification; setup/keygen and execution diagnostics separate',
                   'binaries': {name: {'sha256': sha(path), 'format': command('file', '-b', str(path))} for name, path in binaries.items()},
                   'guests': {name: {'sha256': sha(path), 'filename': path.name} for name, path in guests.items()},
                   'canonical_programs': read(fixture/'programs.json'), 'workload': workload}
    environment['trace_comparison'] = {'canonical_rwasm_interpreters': 'complete trace including all fuel fields', 'wasmi': 'same application trace/state/context/rollback; distinct wasmi fuel schedule, committed in full'}
    if not args.skip_powdr:
        environment['powdr_build'] = read(ROOT/'artifacts/stf-emulation/powdr/build.json')
        copy_tree(ROOT/'artifacts/stf-emulation/powdr/source', out/(tag+'powdr-source'))
    if resuming:
        assert old_environment['threads'] == args.threads and old_environment['samples_per_profile'] == args.samples
        old_environment.setdefault('resumes', []).append(environment)
        (out/(tag+'environment.json')).write_text(json.dumps(environment,indent=2)+'\n')
        environment = old_environment
    (out/'environment.json').write_text(json.dumps(environment, indent=2)+'\n')
    env = dict(os.environ, RUSTC_WRAPPER='', RAYON_NUM_THREADS=str(args.threads))
    env.pop('SP1_DEV_MODE', None)
    env.pop('SP1_MOCK', None)
    previous = read(out/'comparison.json') if resuming and (out/'comparison.json').exists() else {}
    walls = previous.get('process_wall_s', {})

    def run(label, argv, must_fail=False):
        print('START '+label, flush=True)
        start = time.perf_counter()
        if resuming and (out/(label+'.log')).exists():
            shutil.copyfile(out/(label+'.log'), out/(tag+label+'.log'))
        with (out/(label+'.log')).open('wb') as log:
            result = subprocess.run([str(a) for a in argv], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        walls[label] = time.perf_counter()-start
        if (result.returncode == 0) == must_fail:
            raise RuntimeError(label+': '+(out/(label+'.log')).read_text()[-4000:])
        print(f'DONE {label}: {walls[label]:.3f}s wall', flush=True)

    def argv(name, mode, folder):
        if name.startswith('native'):
            extra = ['--software-sha256'] if name == 'native-software' else []
            if workload:
                extra += ['--scaled', workload['rounds_per_frame'], workload['storage_slots']]
            return [binaries['native'], mode, guests[name], folder, 1, *extra]
        if name.startswith('powdr'):
            return [binaries[name], 'bench-stf', mode, guests[name], folder]
        return [binaries[name], mode, guests[name], folder]

    def prepare_powdr(name, folder, label):
        # Serialize the exact expected logical input using the shared host types. This does
        # not execute any app. Only these original input bytes enter the powdr guest.
        mode = 'prepare-powdr-wasmi' if name == 'powdr-wasm' else 'prepare-powdr'
        run(label, [binaries['rwasm-over-rwasm'], mode, guests[name], folder])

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

    runs, diagnostics = previous.get('runs', []), previous.get('diagnostics', {})
    done = {(r['profile'],r['sample']) for r in runs}
    for r in runs:
        assert r['proving']['verified'] and r['fresh_verification']['verified']
        r.setdefault('environment_generation', 0)
    order = ['native', 'rwasm-over-rwasm', 'sp1-rv32', 'openvm-rv32']
    if not args.skip_powdr:
        order.append('powdr-wasm')
        if args.powdr_rwasm_control:
            order.append('powdr-rwasm-control')
    if args.software_control:
        order.append('native-software')
    prefixes = {'rwasm-over-rwasm': 'rwasm-', 'openvm-rv32': 'openvm-rv32-', 'sp1-rv32': 'sp1-', 'powdr-wasm': 'powdr-', 'powdr-rwasm-control': 'powdr-'}
    for sample in range(args.samples):
        for name in order:
            if (name,sample) in done:
                print(f'KEEP verified {name}-{sample}',flush=True)
                continue
            folder = out/f'{name}-{sample}'
            folder.mkdir(exist_ok=resuming)
            if not name.startswith('native'):
                for filename in ('input.json', 'expected.json'):
                    shutil.copyfile(fixture_dirs[name]/filename, folder/filename)
            if name.startswith('powdr'):
                prepare_powdr(name, folder, f'{name}-{sample}-prepare')
            if sample == 0:
                run(name+'-execute', argv(name, 'execute', folder))
                if name.startswith('native'):
                    check_native(folder, read(folder/'execute.json'))
                    segments = read(folder/'segments.json')
                    diagnostics[name] = {'instructions': sum(s['num_insns'] for s in segments), 'physical_segments': len(segments)}
                else:
                    prefix = prefixes[name]+('execution' if name == 'sp1-rv32' else 'execute')
                    execution = read(folder/(prefix+'.json'))
                    assert execution['digest'] == expected_digests[name]
                    diagnostics[name] = execution
            if args.execute_only:
                continue
            for mode in ('prove', 'verify'):
                run(f'{name}-{sample}-{mode}', argv(name, mode, folder))
            prefix = '' if name.startswith('native') else prefixes[name]
            proving, verifying = read(folder/(prefix+'prove.json')), read(folder/(prefix+'verify.json'))
            if name.startswith('native'):
                assert proving['verified'] and verifying['verified'] and proving['statement'] == verifying['statement']
                check_native(folder, proving)
            else:
                assert proving['verified'] and verifying['verified'] and proving['digest'] == verifying['digest'] == expected_digests[name]
            runs.append({'profile': name, 'sample': sample, 'proving': proving, 'fresh_verification': verifying,'environment_generation':generation})
            (out/'comparison.json').write_text(json.dumps({'environment': environment, 'runs': runs, 'diagnostics': diagnostics,
                'complete_normalized_traces_match': True, 'process_wall_s': walls}, indent=2)+'\n')
    if args.execute_only:
        (out/'comparison.json').write_text(json.dumps({'environment':environment,'diagnostics':diagnostics,'runs':[], 'execution_only':True, 'verified':False},indent=2)+'\n')
        return
    # Coherent changed expectations must fail cryptographic verification, and receipt
    # parsers must reject extra or changed proof bytes. Apply to each interpreter VM.
    interpreters = [n for n in order if not n.startswith('native')]
    for name in interpreters:
        source = out/f'{name}-0'
        proof_name = prefixes[name][:-1]+'.proof'
        for case in ('transaction', 'caller', 'output', 'trailing', 'proof-byte'):
            folder = out/'rejections'/name/case
            folder.mkdir(parents=True)
            for filename in ('input.json', 'expected.json', proof_name):
                shutil.copyfile(source/filename, folder/filename)
            if case in ('trailing', 'proof-byte'):
                data = bytearray((folder/proof_name).read_bytes())
                if case == 'trailing': data.append(0)
                else: data[len(data)//2] ^= 1
                (folder/proof_name).write_bytes(data)
            elif case == 'output':
                value = read(folder/'expected.json')
                value['outcome']['output'][0] ^= 1
                (folder/'expected.json').write_text(json.dumps(value))
            else:
                for filename in ('input.json', 'expected.json'):
                    value = read(folder/filename)
                    if case == 'transaction': value['transaction'][0] ^= 1
                    else: value['context']['caller'][0] ^= 1
                    (folder/filename).write_text(json.dumps(value))
            if name.startswith('powdr'):
                prepare_powdr(name, folder, name+'-prepare-reject-'+case)
            run(name+'-reject-'+case, argv(name, 'verify', folder), must_fail=True)
    result = {'environment': environment, 'runs': runs, 'diagnostics': diagnostics, 'complete_normalized_traces_match': True,
              'interpreter_rejection_checks_passed': len(interpreters)*5, 'process_wall_s': walls}
    if workload:
        wrong = argv('native', 'verify', out/'native-0')
        wrong[-2] = workload['rounds_per_frame'] + 1
        run('native-reject-workload', wrong, must_fail=True)
        result['native_workload_rejected'] = True
    (out/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    (out/'sha256sums.json').write_text(json.dumps({str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'sha256sums.json'}, indent=2)+'\n')
    print(out, flush=True)


if __name__ == '__main__':
    main()
