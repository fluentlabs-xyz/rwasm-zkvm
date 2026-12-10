#!/usr/bin/env python3
"""Build once, then prove larger parameterized A -> B -> C cases on five backends."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CASES = {'small': (0, 1), 'compute': (1024, 1), 'storage': (128, 32)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['build', 'run'])
    p.add_argument('--output', type=Path, default=ROOT/'artifacts/stf-emulation/scaled-results')
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--cases', nargs='+', choices=list(CASES), default=list(CASES))
    p.add_argument('--sp1-target-dir', type=Path, default=ROOT/'benchmarks/stf-emulation/sp1/host/target')
    p.add_argument('--powdr-checkout', type=Path, default=ROOT/'artifacts/powdr-app/source')
    a = p.parse_args()
    base = ROOT/'artifacts/stf-emulation'
    fixtures = base/'scaled-fixtures'
    guests = base/'scaled-build'
    env = dict(os.environ, RUSTC_WRAPPER='')
    def run(argv, extra=None):
        print(' '.join(map(str, argv)), flush=True)
        subprocess.run(list(map(str, argv)), cwd=ROOT, env=extra or env, check=True)
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    sp1 = a.sp1_target_dir.resolve()/'release/stf-sp1-emulation-host'
    if a.mode == 'build':
        guests.mkdir(parents=True, exist_ok=True)
        run(['cargo','build','--release','--locked','-p','stf-native-comparison','-p','block-example','-p','stf-openvm-emulation-host','-p','stf-rwasm-emulation-host'])
        for name, (rounds, slots) in CASES.items():
            folder = fixtures/name
            run(['target/release/prepare-scaled',rounds,slots,folder/'rwasm'])
            run(['target/release/prepare-wasmi',folder/'rwasm',folder/'wasmi'])
        modules = json.loads((fixtures/'small/rwasm/programs.json').read_text())
        for name in CASES:
            assert json.loads((fixtures/name/'rwasm/programs.json').read_text()) == modules, 'all cases must use one app catalog'
        build_env = dict(env, STF_EMULATION_FIXTURE=str(fixtures/'small/rwasm'), STF_EMULATION_OUTPUT=str(guests))
        run(['make','unified-kernel'], build_env)
        run(['target/release/build-stf-openvm'], build_env)
        host_env = dict(env, CARGO_TARGET_DIR=str(a.sp1_target_dir.resolve()))
        run(['cargo','build','--release','--locked','--manifest-path','benchmarks/stf-emulation/sp1/host/Cargo.toml'],host_env)
        run([a.sp1_target_dir.resolve()/'release/build-stf-sp1'], build_env)
        manifest = ROOT/'benchmarks/stf-emulation/wasm/program/Cargo.toml'
        for feature, target, filename in [(None,'stf-rwasm-emulation','emulation.wasm'),('wasmi','stf-wasmi-emulation','emulation-wasmi.wasm')]:
            command = ['cargo','build','--release','--locked','--target','wasm32-unknown-unknown','--manifest-path',manifest,'--target-dir',ROOT/'target'/target]
            guest_env = build_env.copy()
            if feature:
                command += ['--features',feature]
                guest_env['RUSTFLAGS']='-C link-arg=--export=BENCH_INPUT -C link-arg=--export=BENCH_OUTPUT'
            run(command, guest_env)
            shutil.copyfile(ROOT/'target'/target/'wasm32-unknown-unknown/release/stf_rwasm_emulation_program.wasm',guests/filename)
        binary = base/'powdr/powdr-wasm'
        metadata = base/'powdr/build.json'
        adapter = ROOT/'benchmarks/stf-emulation/powdr/adapter.rs'
        if not binary.exists() or not metadata.exists() or json.loads(metadata.read_text())['stf_adapter_sha256'] != sha(adapter):
            run(['python3','benchmarks/powdr-app/prepare.py','--stf','--checkout',a.powdr_checkout])
        (guests/'build.json').write_text(json.dumps({'programs':modules,'cases':CASES,'guests':{p.name:sha(p) for p in guests.iterdir() if p.is_file() and p.name!='build.json'},'sp1_binary':str(sp1)},indent=2)+'\n')
        return
    assert a.samples > 0 and a.threads > 0
    build = json.loads((guests/'build.json').read_text())
    for filename, digest in build['guests'].items(): assert sha(guests/filename) == digest
    out = a.output.resolve();out.mkdir(parents=True, exist_ok=True)
    suite = {'cases':{},'threads':a.threads,'samples_per_profile':a.samples,'shared_app_catalog':True,'build':build}
    for name in a.cases:
        folder = out/name
        complete = json.loads((folder/'comparison.json').read_text()) if (folder/'comparison.json').exists() else {}
        if not (a.resume and complete.get('native_workload_rejected') and complete.get('interpreter_rejection_checks_passed')==20 and len(complete.get('runs',[]))==a.samples*5):
            run(['python3','benchmarks/stf-emulation/compare-vms.py','--threads',a.threads,'--samples',a.samples,'--sp1-binary',sp1,'--fixture',fixtures/name/'rwasm','--wasmi-fixture',fixtures/name/'wasmi','--guest-dir',guests,'--output',folder]+(['--resume'] if a.resume else []))
        result = json.loads((folder/'comparison.json').read_text())
        assert len(result['runs'])==a.samples*5 and result['interpreter_rejection_checks_passed']==20 and result['native_workload_rejected']
        suite['cases'][name]={'rounds_per_frame':CASES[name][0],'slots':CASES[name][1],'result':result}
        (out/'suite.json').write_text(json.dumps(suite,indent=2)+'\n')
    print(out,flush=True)


if __name__ == '__main__': main()
