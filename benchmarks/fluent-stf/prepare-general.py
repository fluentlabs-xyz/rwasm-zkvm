#!/usr/bin/env python3
"""Prepare benchmark-local runtime portability changes; never edits a developer checkout."""
from pathlib import Path
import subprocess
import run as common


def main():
    common.prepare_sources()
    root = common.ROOT
    original = root / 'artifacts/fluent-stf/fluentbase'
    destination = root / 'artifacts/fluent-stf/general-fluentbase'
    if not destination.exists():
        common.command(['git', 'clone', '--shared', '--no-checkout', str(original), str(destination)])
        common.command(['git', '-C', str(destination), 'checkout', '--detach', common.FLUENTBASE_REV])
    if common.revision(destination) != common.FLUENTBASE_REV:
        raise RuntimeError('general runtime source revision differs')
    allowed = 'crates/runtime/src/metrics.rs'
    changed = subprocess.check_output(['git', '-C', str(destination), 'diff', '--name-only', 'HEAD'], text=True).splitlines()
    if any(name != allowed for name in changed):
        raise RuntimeError('general runtime source has unrelated modifications')
    source = subprocess.check_output(['git', '-C', str(destination), 'show', 'HEAD:' + allowed], text=True)
    source = source.replace('#[cfg(feature = "std")]', '#[cfg(all(feature = "std", not(any(target_os = "zkvm", target_arch = "wasm32"))))]')
    source = source.replace('#[cfg(not(feature = "std"))]', '#[cfg(any(not(feature = "std"), target_os = "zkvm", target_arch = "wasm32"))]')
    (destination / allowed).write_text(source)
    print('Prepared general runtime: fixed revision; guest wall-clock metrics disabled.')


if __name__ == '__main__':
    main()
