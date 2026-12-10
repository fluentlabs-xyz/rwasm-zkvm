#!/usr/bin/env python3
"""Disambiguate hashbrown's alloc re-export when using nightly -Z build-std.

The pinned rWasm enables hashbrown/alloc, an alias for rustc-std-workspace-alloc.
That crate only re-exports alloc. build-std also injects the real alloc under the
same name; keep that direct binding without changing any dependency source code.
"""
import os
from pathlib import Path
import sys


def guest_args(args):
    if '--crate-name' not in args or args[args.index('--crate-name')+1] != 'hashbrown':
        return args
    externs = [args[i+1] for i, arg in enumerate(args[:-1]) if arg == '--extern']
    if not any(arg.startswith('noprelude:alloc=') for arg in externs):
        return args
    result = []
    i = 0
    while i < len(args):
        if (args[i] == '--extern' and i+1 < len(args)
                and args[i+1].startswith('alloc=')
                and Path(args[i+1].split('=', 1)[1]).name.startswith('librustc_std_workspace_alloc-')):
            i += 2
            continue
        result.append(args[i])
        i += 1
    return result


if __name__ == '__main__':
    os.execvp(sys.argv[1], [sys.argv[1]]+guest_args(sys.argv[2:]))
