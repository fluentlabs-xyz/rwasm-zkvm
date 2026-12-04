"""Shared workload definitions for the native/SP1 comparison."""

SP1_COUNTS = (1, 32, 256, 512)


def add_chain(count):
    return ('(module (func (export "main") (param i32 i32) (result i32)\n'
            + 'local.get 0 local.get 1 i32.add local.set 0\n' * count
            + 'local.get 0))\n')
