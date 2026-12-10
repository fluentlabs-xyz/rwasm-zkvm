#!/usr/bin/env python3
"""Prove matched native blocks with software and native SHA-256, then verify afresh."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_symbols(path):
    """ELF32 function ranges, keeping the reference software SHA compression symbol."""
    data = path.read_bytes()
    assert data[:5] == b'\x7fELF\x01' and data[5] == 1
    offset = struct.unpack_from('<I', data, 32)[0]
    size, count = struct.unpack_from('<HH', data, 46)
    sections = [struct.unpack_from('<10I', data, offset+i*size) for i in range(count)]
    functions = []
    for section in sections:
        if section[1] != 2:
            continue
        strings = sections[section[6]]
        table = data[strings[4]:strings[4]+strings[5]]
        for pos in range(section[4], section[4]+section[5], section[9]):
            name, start, length, info, _, _ = struct.unpack_from('<IIIBBH', data, pos)
            name = table[name:table.index(0, name)].decode()
            if info & 15 == 2 and 'sha256' in name and 'compress' in name:
                functions.append({'start': start, 'end': start+length, 'symbol': name})
    return functions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--baseline-elf', type=Path, help='approved pre-optimization software kernel')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--transactions', type=int, nargs='+', default=[1, 8])
    args = parser.parse_args()
    assert args.threads > 0 and args.samples > 0
    assert len(set(args.transactions)) == len(args.transactions)
    assert all(1 <= n <= 16 for n in args.transactions)
    stamp = datetime.datetime.now(datetime.timezone.utc)
    out = (args.output or ROOT/'artifacts/hashing'/stamp.strftime('%Y%m%dT%H%M%SZ')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), 'output directory must be empty'
    binary = ROOT/'target/release/block-example'
    profiles = [('software', ROOT/'artifacts/stf/unified-software.elf', True),
                ('native', ROOT/'artifacts/stf/unified-native-sha.elf', False),
                ('native-streaming', ROOT/'artifacts/stf/unified.elf', False)]
    if args.baseline_elf:
        profiles.insert(0, ('original', args.baseline_elf.resolve(), True))
    for name, source, _ in profiles:
        shutil.copyfile(source, out/(name+'.elf'))
    command = lambda *cmd: subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
    (out/'source.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD', '--binary'], cwd=ROOT))
    names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).split(b'\0')
    fingerprint = hashlib.sha256()
    for name in sorted(set(n for n in names if n)):
        path = ROOT/os.fsdecode(name)
        if path.is_file():
            fingerprint.update(name+b'\0')
            fingerprint.update(path.read_bytes())
    with tarfile.open(out/'source.tar.gz', 'w:gz') as archive:
        for name in sorted(set(n for n in names if n)):
            path = ROOT/os.fsdecode(name)
            if path.is_file():
                archive.add(path, arcname=os.fsdecode(name), recursive=False)
    environment = {'started_utc': stamp.isoformat(), 'base_commit': command('git', 'rev-parse', 'HEAD'),
                   'source_files_sha256': fingerprint.hexdigest(), 'source_patch_sha256': sha(out/'source.patch'),
                   'source_archive_sha256': sha(out/'source.tar.gz'),
                   'rustc': command('rustc', '-vV'), 'threads': args.threads, 'samples': args.samples,
                   'sample_policy': 'original and native-streaming: samples each; software and native: one ablation sample each',
                   'binary_sha256': sha(binary), 'binary_format': command('file', '-b', str(binary)),
                   'elfs': {name: sha(out/(name+'.elf')) for name, _, _ in profiles},
                   'timing': 'sequential fresh processes; prove includes discovery and verification; constructor/keygen and diagnostic execution separate'}
    for key, field in [('cpu', 'machdep.cpu.brand_string'), ('cores', 'hw.physicalcpu'), ('memory_bytes', 'hw.memsize')]:
        try:
            environment[key] = command('sysctl', '-n', field)
        except (OSError, subprocess.CalledProcessError):
            pass
    (out/'environment.json').write_text(json.dumps(environment, indent=2)+'\n')
    env = dict(os.environ, RUSTC_WRAPPER='', RAYON_NUM_THREADS=str(args.threads))
    runs, reference = [], {}

    def run(name, mode, folder, count, elf, software):
        argv = [str(binary), mode, str(elf), str(folder), str(count)]
        if software:
            argv.append('--software-sha256')
        print('START '+name, flush=True)
        start = time.perf_counter()
        with (out/(name+'.log')).open('wb') as log:
            result = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode:
            raise RuntimeError(name+': '+(out/(name+'.log')).read_text()[-4000:])
        wall = time.perf_counter()-start
        print(f'DONE {name}: {wall:.3f}s wall', flush=True)
        return wall

    # Interleave original and optimized samples to reduce temporal bias. Software
    # and native-only ablations need one sample; the endpoints get --samples each.
    for count in args.transactions:
        for sample in range(args.samples):
            for name, _, software in profiles:
                if sample and name in ('software', 'native'):
                    continue
                folder = out/f'{name}-{count}-{sample}'
                elf = out/(name+'.elf')
                wall = run(f'{name}-{count}-{sample}-prove', 'prove', folder, count, elf, software)
                run(f'{name}-{count}-{sample}-verify', 'verify', folder, count, elf, software)
                proving, verifying = read(folder/'prove.json'), read(folder/'verify.json')
                assert proving['verified'] and verifying['verified']
                assert proving['statement'] == verifying['statement']
                identity = (read(folder/'input.json'), proving['statement'], read(folder/'snapshot.json'))
                if count in reference:
                    assert identity == reference[count], 'full witness, statement or final snapshot differs'
                else:
                    reference[count] = identity
                assert proving['metrics']['frames'] == count*3 and proving['metrics']['interruptions'] == count*10
                assert all(o['output'] == [4, 0, 0, 0] for o in proving['statement']['outcomes'])
                record = {'profile': name, 'transactions': count, 'sample': sample, 'proving': proving,
                          'fresh_verification': verifying, 'process_wall_s': wall}
                if sample == 0:
                    run(f'{name}-{count}-profile', 'profile', folder, count, elf, software)
                    profile, segments = read(folder/'instructions.json'), read(folder/'segments.json')
                    symbols = sha_symbols(elf)
                    compress = sum(v for pc, v in profile['instructions_by_pc'].items()
                                   if any(s['start'] <= int(pc) < s['end'] for s in symbols))
                    assert profile['total_instructions'] == sum(s['num_insns'] for s in segments)
                    assert profile['total_instructions'] == sum(profile[k] for k in ('kernel_instructions', 'app_instructions', 'switch_instructions'))
                    if not software:
                        assert profile['native_sha256_compressions'] > 0 and not symbols
                    record.update({'instructions': {k: v for k, v in profile.items() if k != 'instructions_by_pc'},
                                   'software_sha_compression_instructions': compress, 'software_sha_symbols': symbols,
                                   'physical_segments': len(segments)})
                runs.append(record)
                (out/'comparison.json').write_text(json.dumps({'environment': environment, 'runs': runs,
                    'full_witnesses_statements_and_snapshots_identical': True}, indent=2)+'\n')
    (out/'sha256sums.json').write_text(json.dumps({str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name != 'sha256sums.json'}, indent=2)+'\n')
    print(str(out), flush=True)


if __name__ == '__main__':
    main()
