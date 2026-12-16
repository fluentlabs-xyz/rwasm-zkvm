#!/usr/bin/env python3
"""Build the full core-STF Wasm interpreter guest with locked dependencies."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import run as common
import importlib.util


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signature-tests", action="store_true")
    parser.add_argument("--field-signatures", action="store_true")
    args = parser.parse_args()
    root = common.ROOT
    prepare = importlib.util.spec_from_file_location('prepare_general', Path(__file__).with_name('prepare-general.py'))
    module = importlib.util.module_from_spec(prepare)
    prepare.loader.exec_module(module)
    module.main()
    suffix = '-field' if args.field_signatures else ''
    target = root / ('target/fluent-general-wasm' + suffix)
    guest = root / ('benchmarks/fluent-stf/general-wasm' + suffix)
    env = dict(os.environ, RUSTC_WRAPPER='', CARGO_TARGET_DIR=str(target),
               CARGO_BUILD_JOBS='6', RUSTFLAGS='--cfg getrandom_backend="custom"')
    common.command(['cargo', '+1.96.0', 'build', '--release', '--locked', '--offline',
                    '--target', 'wasm32-unknown-unknown', '--manifest-path',
                    str(guest / 'Cargo.toml')] + (['--features', 'signature-tests'] if args.signature_tests else []), cwd=root, env=env)
    source = target / ('wasm32-unknown-unknown/release/fluent_general_wasm' + suffix.replace('-', '_') + '.wasm')
    output = root / 'artifacts/fluent-stf' / (('signature-test-field-stf.wasm' if args.field_signatures else 'signature-test-stf.wasm') if args.signature_tests else ('general-stf-field.wasm' if args.field_signatures else 'general-stf.wasm'))
    common.command(['wasm-opt', '-Oz', '--gufa-optimizing', '--enable-multivalue',
                    '--enable-bulk-memory', str(source), '-o', str(output)])
    metadata = {'rust': subprocess.check_output(['rustc', '+1.96.0', '--version'], text=True).strip(),
                'binaryen': subprocess.check_output(['wasm-opt', '--version'], text=True).strip(),
                'sha256': common.sha(output), 'source_sha256': common.sha(source),
                'cargo_lock_sha256': common.sha(guest / 'Cargo.lock')}
    output.with_suffix('.build.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
