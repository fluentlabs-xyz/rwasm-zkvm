#!/usr/bin/env python3
"""Real unified block proofs versus native fragment composition and SP1 emulation."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--transactions', nargs='+', type=int, default=[1, 8])
    parser.add_argument('--sp1-binary', type=Path, default=ROOT/'benchmarks/stf-emulation/sp1/host/target/release/stf-sp1-emulation-host')
    args = parser.parse_args()
    assert args.threads > 0 and 1 in args.transactions
    assert len(set(args.transactions)) == len(args.transactions)
    assert all(1 <= n <= 16 for n in args.transactions)
    stamp = datetime.datetime.now(datetime.timezone.utc)
    out = (args.output or ROOT/'artifacts/unified'/stamp.strftime('comparison-%Y%m%dT%H%M%SZ')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), 'output directory must be empty'
    block = ROOT/'target/release/block-example'
    native = ROOT/'target/release/stf-native-comparison'
    sp1 = args.sp1_binary.resolve()
    for filename, source in [('unified.elf',ROOT/'artifacts/stf/unified.elf'), ('continuation.elf',ROOT/'artifacts/stf/continuation.elf'), ('emulation-rv32.elf',ROOT/'artifacts/stf-emulation/emulation-rv32.elf')]:
        shutil.copyfile(source, out/filename)
    baseline = out/'baselines'
    shutil.copytree(ROOT/'artifacts/stf-emulation/fixture', baseline)
    command = lambda *cmd: subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
    (out/'source.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--binary'],cwd=ROOT))
    names = subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).split(b'\0')
    fingerprint = hashlib.sha256()
    for name in sorted(set(n for n in names if n)):
        path = ROOT/os.fsdecode(name)
        if path.is_file():
            fingerprint.update(name+b'\0'); fingerprint.update(path.read_bytes())
    environment = {'started_utc':stamp.isoformat(), 'base_commit':command('git','rev-parse','HEAD'),
                   'source_tree':command('git','write-tree'), 'source_files_sha256':fingerprint.hexdigest(),
                   'source_patch_sha256':sha(out/'source.patch'), 'rustc':command('rustc','-vV'),
                   'threads':args.threads, 'samples_per_profile':1, 'device':'CPU',
                   'binaries':{name:{'sha256':sha(path),'format':command('file','-b',str(path))} for name,path in [('unified',block),('native',native),('sp1',sp1)]},
                   'elfs':{name:sha(out/name) for name in ('unified.elf','continuation.elf','emulation-rv32.elf')},
                   'timing':'sequential fresh processes; full API including preparation and verification; setup/keygen and diagnostic execution separate'}
    for key, field in [('cpu','machdep.cpu.brand_string'),('cores','hw.physicalcpu'),('memory_bytes','hw.memsize')]:
        try: environment[key] = command('sysctl','-n',field)
        except (OSError,subprocess.CalledProcessError): pass
    (out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    env = dict(os.environ,RUSTC_WRAPPER='',RAYON_NUM_THREADS=str(args.threads))
    env.pop('SP1_DEV_MODE',None);env.pop('SP1_MOCK',None)
    walls = {}

    def run(name, argv):
        print('START '+name,flush=True)
        started = time.perf_counter()
        with (out/(name+'.log')).open('wb') as log:
            result = subprocess.run([str(x) for x in argv],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        walls[name] = time.perf_counter()-started
        if result.returncode:
            raise RuntimeError(name+': '+(out/(name+'.log')).read_text()[-4000:])
        print(f'DONE {name}: {walls[name]:.3f}s wall',flush=True)

    expected = read(baseline/'expected.json')

    def assert_trace(count, folder, report):
        inp = read(folder/'input.json')
        assert inp['policy'] == expected['policy']
        assert report['statement']['initial_state'] == expected['initial_state']
        assert report['statement']['final_state'] == expected['final_state']
        assert read(folder/'snapshot.json') == expected['snapshot']
        for tx in inp['transactions']:
            assert tx['transaction']['request']==expected['request'] and tx['transaction']['context']==expected['context']
            frames = [{key:f[key] for key in ('request','outcome','calls')} for f in tx['frames']]
            assert frames == expected['frames'], 'native unified trace differs from emulation'
        if count==1: assert inp['transactions'][0]['transaction']['id']==expected['transaction']

    runs = []
    for count in args.transactions:
        folder = out/f'unified-{count}'
        for mode in ('execute','prove','verify'):
            run(f'unified-{count}-{mode}',[block,mode,out/'unified.elf',folder,count])
            if mode == 'execute': assert_trace(count,folder,read(folder/'execute.json'))
        proving = read(folder/'prove.json'); verifying = read(folder/'verify.json')
        segments = read(folder/'segments.json')
        assert proving['statement'] == verifying['statement']
        assert proving['metrics']['frames'] == count*3 and proving['metrics']['interruptions'] == count*10
        assert all(o['output']==[4,0,0,0] for o in proving['statement']['outcomes'])
        runs.append({'transactions':count,'proving':proving,'fresh_verification':verifying,
                     'physical_segments':len(segments),'native_instructions_executed':sum(s['num_insns'] for s in segments)})
    run('native-prove',[native,'prove',out/'continuation.elf',baseline])
    run('native-verify',[native,'verify',out/'continuation.elf',baseline])
    run('sp1-execute',[sp1,'execute',out/'emulation-rv32.elf',baseline])
    run('sp1-prove',[sp1,'prove',out/'emulation-rv32.elf',baseline])
    run('sp1-verify',[sp1,'verify',out/'emulation-rv32.elf',baseline])
    assert read(baseline/'openvm-projection.json') == expected
    for count in args.transactions:
        folder = out/f'unified-{count}'
        assert_trace(count,folder,read(folder/'prove.json'))
    native_report = read(baseline/'openvm-prove.json'); sp1_report = read(baseline/'sp1-prove.json')
    assert native_report['digest']==sp1_report['digest']==read(baseline/'sp1-verify.json')['digest']
    single = next(r for r in runs if r['transactions']==1)['proving']['operation_ms']
    result = {'environment':environment,'unified':runs,'native':native_report,'native_fresh_verification':read(baseline/'openvm-verify.json'),
              'sp1':sp1_report,'sp1_fresh_verification':read(baseline/'sp1-verify.json'),'sp1_execution':read(baseline/'sp1-execution.json'),
              'complete_normalized_traces_match':True,'native_over_unified_ratio':native_report['operation_ms']/single,
              'sp1_over_unified_ratio':sp1_report['operation_ms']/single,'process_wall_s':walls}
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    hashes = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='sha256sums.json'}
    (out/'sha256sums.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps({'native_over_unified_ratio':result['native_over_unified_ratio'],'sp1_over_unified_ratio':result['sp1_over_unified_ratio'],'output':str(out)},indent=2),flush=True)


if __name__ == '__main__':
    main()
