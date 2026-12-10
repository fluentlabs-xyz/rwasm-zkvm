#!/usr/bin/env python3
"""Build a pinned powdr-wasm with a benchmark-only receipt/input adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REV = "7c246ef25945140b629f5f03da6d4ba97977f53c"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkout", type=Path, default=ROOT / "artifacts/powdr-app/source")
parser.add_argument("--stf", action="store_true", help="save the STF recursive benchmark binary separately")
args = parser.parse_args()
checkout = args.checkout.resolve()
env = os.environ.copy()
env["RUSTC_WRAPPER"] = ""

def run(*command, **kwargs):
    return subprocess.run([str(x) for x in command], env=env, check=True, **kwargs)

if not checkout.exists():
    run("git", "-c", "url.https://github.com/.insteadOf=git@github.com:", "clone", "--no-checkout",
        "https://github.com/powdr-labs/powdr-wasm.git", checkout)
    run("git", "-C", checkout, "checkout", "--detach", REV)
head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
assert head == REV, f"expected pinned powdr-wasm {REV}, got {head}"
main = checkout / "powdr-wasm/src/main.rs"
original = subprocess.check_output(["git", "-C", str(checkout), "show", "HEAD:powdr-wasm/src/main.rs"], text=True)
anchor = 'fn main() -> Result<(), Box<dyn std::error::Error>> {'
assert original.count(anchor) == 1
patched = "mod benchmark_adapter;\n" + original.replace(anchor, anchor + '''
    if std::env::args().nth(1).as_deref() == Some("bench") {
        return benchmark_adapter::main().map_err(Into::into);
    }''')
previous_patch = patched
thread_anchor = "let num_threads = num_cpus::get().max(1);"
assert patched.count(thread_anchor) == 1
patched = patched.replace(thread_anchor, '''// A stable built-in assignment is required when a fresh verifier recompiles the Wasm.
        let num_threads = if std::env::args().nth(1).as_deref() == Some("bench") { 1 } else { num_cpus::get().max(1) };''')
previous_deterministic = patched
patched = 'mod benchmark_stf_adapter;\n' + patched.replace(anchor, anchor + '''
    if std::env::args().nth(1).as_deref() == Some("bench-stf") {
        return benchmark_stf_adapter::main().map_err(Into::into);
    }''')
patched = patched.replace('std::env::args().nth(1).as_deref() == Some("bench") { 1 }',
                          'matches!(std::env::args().nth(1).as_deref(), Some("bench" | "bench-stf")) { 1 }')
assert main.read_text() in (original, previous_patch, previous_deterministic, patched), "preserve unexpected upstream edits"
status = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
allowed = {"powdr-wasm/src/main.rs", "powdr-wasm/src/benchmark_adapter.rs", "powdr-wasm/src/benchmark_stf_adapter.rs"}
assert all(line[3:] in allowed for line in status.splitlines()), "preserve unrelated checkout edits"
main.write_text(patched)
shutil.copyfile(Path(__file__).with_name("adapter.rs"), main.with_name("benchmark_adapter.rs"))
shutil.copyfile(ROOT / "benchmarks/stf-emulation/powdr/adapter.rs", main.with_name("benchmark_stf_adapter.rs"))
# Apple clang lacks the Wasm backend. LLVM clang plus Rust's wasm-compatible lld works.
if os.uname().sysname == "Darwin" and Path("/opt/homebrew/opt/llvm/bin/clang").exists():
    rustc = Path(subprocess.check_output(["rustup", "which", "--toolchain", "1.93.1", "rustc"], text=True).strip())
    host = next(line.split(": ", 1)[1] for line in subprocess.check_output([rustc, "-vV"], text=True).splitlines() if line.startswith("host:"))
    tools = ROOT / "artifacts/powdr-app/tools"
    tools.mkdir(parents=True, exist_ok=True)
    linker = tools / "wasm-ld"
    if not linker.exists():
        linker.symlink_to(rustc.parent.parent / "lib/rustlib" / host / "bin/rust-lld")
    env["PATH"] = f"/opt/homebrew/opt/llvm/bin:{tools}:" + env["PATH"]
assert shutil.which("wat2wasm", path=env["PATH"]), "install wabt (wat2wasm)"
run("cargo", "+1.93.1", "build", "--release", "--locked", "-p", "powdr-wasm", cwd=checkout)
output = ROOT / ("artifacts/stf-emulation/powdr" if args.stf else "artifacts/powdr-app")
output.mkdir(parents=True, exist_ok=True)
binary = checkout / "target/release/powdr-wasm"
shutil.copy2(binary, output / "powdr-wasm")
if args.stf:
    source = output / "source"
    source.mkdir(exist_ok=True)
    shutil.copyfile(main, source / "patched-main.rs")
    shutil.copyfile(checkout / "Cargo.lock", source / "Cargo.lock")
    (source / "upstream.patch").write_bytes(subprocess.check_output(["git", "-C", str(checkout), "diff", "HEAD", "--binary"]))
metadata = {"repository":"https://github.com/powdr-labs/powdr-wasm", "revision": REV,
            "rust_toolchain":"1.93.1", "upstream_toolchain":"1.91.1", "autoprecompiles":0, "compilation_threads":1,
            "adapter_sha256":hashlib.sha256(main.with_name("benchmark_adapter.rs").read_bytes()).hexdigest(),
            "stf_adapter_sha256":hashlib.sha256(main.with_name("benchmark_stf_adapter.rs").read_bytes()).hexdigest(),
            "patched_main_sha256":hashlib.sha256(main.read_bytes()).hexdigest(),
            "lock_sha256":hashlib.sha256((checkout / "Cargo.lock").read_bytes()).hexdigest(),
            "binary_sha256":hashlib.sha256(binary.read_bytes()).hexdigest()}
(output / "build.json").write_text(json.dumps(metadata, indent=2) + "\n")
