#!/usr/bin/env python3
"""Matched native OpenVM aggregation versus one emulated SP1 RV32 transaction."""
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

ROOT = Path(__file__).resolve().parents[2]

def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--sp1-binary', type=Path, default=ROOT/'benchmarks/stf-emulation/sp1/host/target/release/stf-sp1-emulation-host')
    parser.add_argument('--include-core', action='store_true', help='also measure an SP1 Core receipt as a separate diagnostic')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    stamp = datetime.datetime.now(datetime.timezone.utc)
    out = (args.output or ROOT/'artifacts/stf-emulation'/stamp.strftime('comparison-%Y%m%dT%H%M%SZ')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('output directory must be empty')
    fixture = ROOT/'artifacts/stf-emulation/fixture'
    for path in fixture.iterdir():
        if path.is_file():
            shutil.copyfile(path, out/path.name)
    native = ROOT/'target/release/stf-native-comparison'
    sp1 = args.sp1_binary.resolve()
    openvm_elf = out/'continuation.elf'
    sp1_elf = out/'emulation-rv32.elf'
    shutil.copyfile(ROOT/'artifacts/stf/continuation.elf', openvm_elf)
    shutil.copyfile(ROOT/'artifacts/stf-emulation/emulation-rv32.elf', sp1_elf)
    original = subprocess.check_output(['git', 'diff', 'HEAD', '--binary'], cwd=ROOT)
    (out/'source.patch').write_bytes(original)
    files = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).split(b'\0')
    source = hashlib.sha256()
    for name in sorted(set(files)):
        if name and (ROOT/os.fsdecode(name)).is_file():
            source.update(name+b'\0');source.update((ROOT/os.fsdecode(name)).read_bytes())
    environment = {'started_utc': stamp.isoformat(), 'source_commit': command('git','rev-parse','HEAD'),
                   'source_files_sha256': source.hexdigest(), 'source_patch_sha256': sha(out/'source.patch'),
                   'rustc': command('rustc','--version'), 'rustc_host': command('rustc','-vV').split('host: ')[1].splitlines()[0],
                   'native_binary_sha256': sha(native), 'sp1_binary_sha256': sha(sp1),
                   'native_binary_format': command('file','-b',str(native)), 'sp1_binary_format': command('file','-b',str(sp1)),
                   'openvm_elf_sha256': sha(openvm_elf), 'sp1_elf_sha256': sha(sp1_elf),
                   'rayon_num_threads': args.threads, 'logical_cores': os.cpu_count(),
                   'samples_per_profile': 1, 'device': 'CPU',
                   'profiles': {'openvm': 'v2.1.0 native application fragments + shared recursive STF proof, production 100-bit constructors',
                                'sp1': 'v5.2.4 RV32IM, canonical rWasm interpreter + shared journal inside one guest, compressed recursive proof; SDK defaults'},
                   'sha256': 'unpatched software SHA-256 in shared transition types on both guest paths',
                   'execution': 'sequential fresh processes; compilation/setup and standalone SP1 execution excluded from proving API timing'}
    if platform.system() == 'Darwin':
        try:
            environment.update(cpu=command('sysctl','-n','machdep.cpu.brand_string'), physical_cores=int(command('sysctl','-n','hw.physicalcpu')), memory_bytes=int(command('sysctl','-n','hw.memsize')))
        except (OSError, subprocess.CalledProcessError) as error:
            environment['hardware_probe_error'] = str(error)
    (out/'environment.json').write_text(json.dumps(environment, indent=2))
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), RUSTC_WRAPPER='')
    env.pop('SP1_DEV_MODE', None)
    env.pop('SP1_MOCK', None)
    runs = [('sp1-execute',sp1,'execute',sp1_elf),('openvm-prove',native,'prove',openvm_elf),('openvm-verify',native,'verify',openvm_elf),('sp1-prove',sp1,'prove',sp1_elf),('sp1-verify',sp1,'verify',sp1_elf)]
    if args.include_core:
        runs += [('sp1-core',sp1,'core',sp1_elf),('sp1-verify-core',sp1,'verify-core',sp1_elf)]
    wall = {}
    for name,binary,mode,elf in runs:
        print('START '+name, flush=True)
        start = time.perf_counter()
        with (out/(name+'.log')).open('wb') as log:
            result = subprocess.run([str(binary),mode,str(elf),str(out)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        wall[name] = (time.perf_counter()-start)*1000
        if result.returncode:
            raise RuntimeError(f'{name} failed: {(out/(name+".log")).read_text()[-5000:]}')
        print(f'DONE {name}: {wall[name]/1000:.3f}s wall', flush=True)
    native_run = json.loads((out/'openvm-prove.json').read_text())
    native_verify = json.loads((out/'openvm-verify.json').read_text())
    sp1_run = json.loads((out/'sp1-prove.json').read_text())
    sp1_verify = json.loads((out/'sp1-verify.json').read_text())
    expected = json.loads((out/'expected.json').read_text())
    projection = json.loads((out/'openvm-projection.json').read_text())
    assert projection == expected, 'native/emulated frame or final state mismatch'
    assert native_run['digest'] == native_verify['digest'] == sp1_run['digest'] == sp1_verify['digest']
    assert len(expected['frames']) == 3 and sum(len(f['calls']) for f in expected['frames']) == 10
    assert expected['outcome']['output'] == [4,0,0,0] and expected['frames'][2]['outcome']['exit_code'] == -1
    # Coherent changed input/expected statements must fail fresh proof verification.
    rejections = []
    for backend,binary,elf in [('openvm',native,openvm_elf),('sp1',sp1,sp1_elf)]:
        for case in ('transaction','caller','trailing'):
            folder = out/'rejections'/backend/case;folder.mkdir(parents=True)
            for filename in ('input.json','expected.json','openvm.proof' if backend=='openvm' else 'sp1.proof'):
                shutil.copyfile(out/filename,folder/filename)
            if case == 'trailing':
                proof = folder/('openvm.proof' if backend=='openvm' else 'sp1.proof')
                proof.write_bytes(proof.read_bytes()+b'\0')
            else:
                for filename in ('input.json','expected.json'):
                    data = json.loads((folder/filename).read_text())
                    if case == 'transaction': data['transaction'][0] ^= 1
                    else: data['context']['caller'][0] ^= 1
                    (folder/filename).write_text(json.dumps(data))
            with (folder/'verify.log').open('wb') as log:
                result = subprocess.run([str(binary),'verify',str(elf),str(folder)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            assert result.returncode != 0, f'{backend} accepted changed {case}'
            rejections.append({'backend':backend,'case':case,'rejected':True})
    summary = {'openvm_prove_api_s':native_run['operation_ms']/1000,
               'sp1_compressed_prove_and_verify_s':sp1_run['operation_ms']/1000,
               'sp1_compressed_proving_s':sp1_run['proving_ms']/1000,
               'openvm_cold_verify_api_s':native_verify['verification_ms']/1000,
               'sp1_cold_verify_api_s':sp1_verify['verification_ms']/1000,
               'sp1_vs_openvm_ratio':sp1_run['operation_ms']/native_run['operation_ms'],
               'openvm_receipt_bytes':native_run['receipt_bytes'],'sp1_receipt_bytes':sp1_run['receipt_bytes']}
    report = {'environment':environment,'summary':summary,'same_frames_requests_calls_outcomes_fuel_context_and_state':True,
              'openvm':native_run,'sp1':sp1_run,'sp1_execution':json.loads((out/'sp1-execution.json').read_text()),
              'openvm_verification':native_verify,'sp1_verification':sp1_verify,'process_wall_ms':wall,'rejections':rejections}
    if args.include_core:report['sp1_core']=json.loads((out/'sp1-core.json').read_text())
    (out/'comparison.json').write_text(json.dumps(report,indent=2))
    hashes = {str(path.relative_to(out)):sha(path) for path in out.rglob('*') if path.is_file()}
    (out/'sha256sums.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    print(f'Artifacts: {out}',flush=True)

if __name__ == '__main__':
    main()
