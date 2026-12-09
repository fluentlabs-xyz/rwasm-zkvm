#!/usr/bin/env python3
"""Compare the same chess application as Wasm/rWasm and native OpenVM RV32, native SP1 RV32 and powdr-wasm."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backends", nargs="+", choices=("openvm-rwasm", "openvm-native-rv32", "sp1-native-rv32", "powdr-wasm"), default=["openvm-rwasm", "openvm-native-rv32", "sp1-native-rv32", "powdr-wasm"])
parser.add_argument("--output", type=Path, default=ROOT / "artifacts/app-comparison-all")
parser.add_argument("--repetitions", type=int, default=3)
parser.add_argument("--warmups", type=int, default=1)
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--timeout", type=int, default=300)
parser.add_argument("--summarize-only", action="store_true")
parser.add_argument("--host-cpu")
parser.add_argument("--host-memory-bytes", type=int)
args = parser.parse_args()
if min(args.repetitions, args.threads, args.timeout) < 1 or args.warmups < 0:
    parser.error("repetitions, threads and timeout must be positive; warmups must be nonnegative")
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
build = ROOT / "artifacts/app-comparison/build/wasm/build.json"
wasm_build = json.loads(build.read_text())
wasm = Path(wasm_build["apps"]["chess"]["wasm"])
elf = ROOT / "artifacts/sp1-app/chess-rv32.elf"
native = ROOT / "target/release/rwasm-app-bench"
cli = ROOT / "target/release/rwasm-openvm"
sp1 = ROOT / "benchmarks/sp1-app/host/target/release/sp1-app-bench"
openvm = ROOT / "target/release/openvm-app-bench"
openvm_elf = ROOT / "artifacts/openvm-app/chess-rv32.elf"
powdr = ROOT / "artifacts/powdr-app/powdr-wasm"
powdr_wasm = ROOT / "benchmarks/powdr-app/program/target/wasm32-unknown-unknown/release/chess_powdr_wasm.wasm"
backends = tuple(args.backends)
if len(set(backends)) != len(backends):
    parser.error("backends must be unique")
backend_code = {"openvm-rwasm": wasm, "sp1-native-rv32": elf, "openvm-native-rv32": openvm_elf, "powdr-wasm": powdr_wasm}
backend_host = {"openvm-rwasm": [native], "sp1-native-rv32": [sp1], "openvm-native-rv32": [openvm], "powdr-wasm": [powdr, "bench"]}
environment = os.environ.copy()
environment.update(RAYON_NUM_THREADS=str(args.threads), TOKIO_WORKER_THREADS=str(args.threads))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def hardware(name):
    try:
        p = subprocess.run(["sysctl", "-n", name], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, universal_newlines=True)
        return p.stdout.strip() if p.returncode == 0 else None
    except OSError:
        return None


def run(command, label, expect_success=True):
    log = out / (label + ".log")
    with log.open("w") as stream:
        started = time.perf_counter()
        process = subprocess.Popen([str(x) for x in command], cwd=ROOT,
                                   env=environment, stdout=stream, stderr=subprocess.STDOUT)
        timer = threading.Timer(args.timeout, process.kill)
        timer.start()
        try:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
        finally:
            timer.cancel()
    if (process.returncode == 0) != expect_success:
        raise RuntimeError(f"unexpected result for {label}: {process.returncode}\n{log.read_text()[-4000:]}")
    rss = usage.ru_maxrss * (1024 if os.uname().sysname == "Linux" else 1)
    return {"wall_ms": (time.perf_counter() - started) * 1000, "peak_rss_bytes": rss}


def verify_command(backend, context, receipt, code=None, header=None):
    if backend == "openvm-rwasm":
        return [cli, "verify-fluent", code or wasm, "main", "100000000", context, receipt]
    return backend_host[backend] + ["verify", code or backend_code[backend], context, str(header or manifest["header_bytes"]), receipt]


def changed_elf(data):
    """Alter an immediate of a valid instruction in an executable ELF32 section."""
    assert data[:4] == b"\x7fELF" and data[4:6] == b"\x01\x01"
    shoff = struct.unpack_from("<I", data, 32)[0]
    entsize, count = struct.unpack_from("<HH", data, 46)
    for index in range(count):
        section = struct.unpack_from("<IIIIII", data, shoff + index * entsize)
        _, kind, flags, _, offset, size = section
        if kind == 1 and flags & 4:
            for position in range(offset, offset + size - 3, 4):
                word = struct.unpack_from("<I", data, position)[0]
                if word & 0x7F in (0x13, 0x17, 0x37):
                    result = bytearray(data)
                    struct.pack_into("<I", result, position, word ^ (1 << 20))
                    return bytes(result)
    raise RuntimeError("no suitable RISC-V instruction for the code-binding test")


if args.summarize_only:
    metadata = json.loads((out / "run.json").read_text())
    manifest = json.loads((out / "inputs/cases.json").read_text())
    if any(metadata[key] != getattr(args, key) for key in ("repetitions", "warmups", "threads")):
        parser.error("summary arguments must match run.json")
    assert metadata["backends"] == list(backends), "summary backends must match run.json"
else:
    if (out / "run.json").exists():
        parser.error("output already contains a run; use another output directory or --summarize-only")
    assert digest(wasm) == wasm_build["apps"]["chess"]["wasm_sha256"]
    assert elf.read_bytes()[4] == 1, "native comparison requires RV32 ELF"
    subprocess.run([str(native), "prepare", str(build), str(out / "inputs")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env=environment)
    manifest = json.loads((out / "inputs/cases.json").read_text())
    files = []
    for pattern in ("Cargo.*", "rust-toolchain.toml", "crates/**/*.rs", "crates/*/Cargo.toml",
                    "examples/apps/**/*.rs", "examples/apps/**/*.toml", "examples/apps/**/Cargo.lock",
                    "examples/apps/build.py", "benchmarks/native/**/*.rs", "benchmarks/native/Cargo.toml",
                    "benchmarks/sp1-app/**/*.rs", "benchmarks/sp1-app/**/Cargo.toml",
                    "benchmarks/sp1-app/**/Cargo.lock", "benchmarks/scripts/compare-apps.py", "benchmarks/openvm-app/**/*.rs", "benchmarks/openvm-app/**/*.toml", "benchmarks/openvm-app/**/Cargo.lock", "benchmarks/powdr-app/*.rs", "benchmarks/powdr-app/*.py", "benchmarks/powdr-app/program/**/*.rs", "benchmarks/powdr-app/program/*.toml", "benchmarks/powdr-app/program/Cargo.lock"):
        files.extend(p for p in ROOT.glob(pattern) if "target" not in p.relative_to(ROOT).parts)
    source = {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))}
    memory = hardware("hw.memsize")
    recorded_build = json.loads(json.dumps(wasm_build))
    for app in recorded_build["apps"].values():
        app["wasm"] = str(Path(app["wasm"]).relative_to(ROOT))
    metadata = {"measured_at_utc": datetime.now(timezone.utc).isoformat(),
                "host": {"os": os.uname().sysname, "arch": os.uname().machine,
                         "cpu": args.host_cpu or hardware("machdep.cpu.brand_string"),
                         "memory_bytes": args.host_memory_bytes or (int(memory) if memory else None)},
                "backends": list(backends), "threads": args.threads, "repetitions": args.repetitions, "warmups": args.warmups,
                "source_files_sha256": source,
                "source_sha256": hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
                "artifacts_sha256": {str(p.relative_to(ROOT)): digest(p) for p in set([cli] + [backend_code[b] for b in backends] + [backend_host[b][0] for b in backends])},
                "wasm_build": recorded_build, "native_openvm_version":"v2.1.0",
                "openvm_profile":{"log_trace_height":20,"security_constructor":"app_params_with_100_bits_security","public_values":64,"register_bytes":128},
                "powdr_build":json.loads((ROOT / "artifacts/powdr-app/build.json").read_text()) if "powdr-wasm" in backends else None, "native_sp1_version": "v5.2.4", "native_guest_isa": "rv32im",
                "statement": "same public framed input, SDK header length and successful empty application output; code authenticated by each backend",
                "fuel_policy": "OpenVM enforces 100000000 rWasm fuel; native Rust OpenVM/SP1 and powdr-wasm have no rWasm fuel instrumentation"}
    metadata["guest_compilers"] = {
        "wasm":"Rust 1.93.1, wasm32-unknown-unknown",
        "openvm_native":"nightly-2026-02-28, riscv32im-risc0-zkvm-elf, openvm-build v2.1.0",
        "sp1_native":"Succinct toolchain rustc 1.93.0-dev, SP1 v5.2.4 build helper",
        "powdr_wasm":"Rust 1.93.1, wasm32-unknown-unknown"}
    archive = out / "code"
    archive.mkdir(exist_ok=True)
    for backend in backends:
        path = backend_code[backend]
        (archive / (backend + path.suffix)).write_bytes(path.read_bytes())
    write(out / "run.json", metadata)

records = []
for case in manifest["cases"]:
    context = Path(case["context"])
    if not context.is_absolute():
        context = out / "inputs" / context
    for repetition in range(-args.warmups, args.repetitions):
        for backend in backends:
            label = f"{case['name']}-{backend}-{repetition}"
            report_path, receipt = out / (label + ".json"), out / (label + ".bin")
            if not args.summarize_only:
                print("Running " + label, flush=True)
                if backend == "openvm-rwasm":
                    command = [native, wasm, context, receipt, report_path]
                else:
                    command = backend_host[backend] + ["prove", backend_code[backend], context, str(manifest["header_bytes"]), receipt, report_path]
                process = run(command, label)
                report = json.loads(report_path.read_text())
                verification = run(verify_command(backend, context, receipt), label + "-verify")
                report.update(process)
                report.update(case=case["name"], repetition=repetition, warmup=repetition < 0,
                              threads_requested=args.threads, input_sha256=case["input_sha256"],
                              verified_in_separate_process=True, fresh_verification_process=verification)
                report["online_ms"] = report.get("preparation_ms", 0) + report["proving_ms"] + report["verification_ms"]
                write(report_path, report)
            else:
                report = json.loads(report_path.read_text())
            assert report["backend"] == backend and report["verified_in_separate_process"]
            assert report["outcome"] == {"exit_code": 0, "output": []}
            assert report["input_sha256"] == case["input_sha256"] and report["repetition"] == repetition
            records.append(report)

checks = {}
case = manifest["cases"][0]
context = Path(case["context"])
if not context.is_absolute():
    context = out / "inputs" / context
changed = json.loads(context.read_text())
changed["input"][0] ^= 1  # Unused context byte: the app would still return the same output.
changed_context = out / "changed-context.json"
write(changed_context, changed)
for backend in backends:
    receipt = out / f"{case['name']}-{backend}-0.bin"
    run(verify_command(backend, changed_context, receipt), backend + "-reject-input", False)
    trailing = out / (backend + "-trailing.bin")
    trailing.write_bytes(receipt.read_bytes() + b"x")
    run(verify_command(backend, context, trailing), backend + "-reject-trailing", False)
    if backend in ("openvm-rwasm", "powdr-wasm"):
        data = bytearray(backend_code[backend].read_bytes())
        offset = data.find(b"not a checkmate")
        assert offset >= 0
        data[offset] ^= 1
        code = out / (backend + "-changed.wasm")
        code.write_bytes(data)
    else:
        code = out / (backend + "-changed.elf")
        code.write_bytes(changed_elf(backend_code[backend].read_bytes()))
    if backend != "openvm-rwasm":
        run(verify_command(backend, context, receipt, header=manifest["header_bytes"] + 1),
            backend + "-reject-header", False)
    run(verify_command(backend, context, receipt, code=code), backend + "-reject-code", False)
    checks[backend] = {"changed_input_rejected": True, "trailing_receipt_rejected": True,
                       "changed_code_rejected": True}
    if backend != "openvm-rwasm":
        checks[backend]["changed_header_rejected"] = True

# All three new/direct adapters must actually execute chess, rather than merely reveal success.
not_mate = json.loads(context.read_text())
data = bytes(not_mate["input"])
assert data.count(b"Qf7") == 1
not_mate["input"] = list(data.replace(b"Qf7", b"Qd6"))
not_mate_path = out / "not-checkmate.json"
write(not_mate_path, not_mate)
for backend in backends:
    if backend == "openvm-rwasm":
        continue  # Framework errors produce a proved trap; covered by the application E2E suite.
    run(backend_host[backend] + ["prove", backend_code[backend], not_mate_path,
        str(manifest["header_bytes"]), out / (backend + "-invalid.bin"), out / (backend + "-invalid.json")],
        backend + "-reject-not-checkmate", False)
    checks[backend]["non_checkmate_rejected"] = True

rows = []
for case in manifest["cases"]:
    for backend in backends:
        samples = [r for r in records if r["case"] == case["name"] and r["backend"] == backend and not r["warmup"]]
        assert len(samples) == args.repetitions
        row = {"case": case["name"], "backend": backend, "outcome": samples[0]["outcome"]}
        for key in ("proving_ms", "verification_ms", "online_ms", "wall_ms", "peak_rss_bytes", "receipt_bytes"):
            values = [s[key] for s in samples]
            row[key] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
        rows.append(row)
summary = dict(metadata, schema="rwasm-zkvm/native-application-comparison/v1", complete=True,
               proof_stage="unaggregated CPU execution proofs; OpenVM v2.1.0 paths share circuit/profile; SP1 and powdr fork parameters differ",
               cases=manifest["cases"], rows=rows, samples=records, adversarial_checks=checks)
write(out / "summary.json", summary)
for row in rows:
    print(f"{row['case']:18} {row['backend']:18} prove={row['proving_ms']['median']/1000:.3f}s "
          f"verify={row['verification_ms']['median']:.1f}ms RSS={row['peak_rss_bytes']['median']/1e9:.2f}GB")
print("Saved " + str(out / "summary.json"))
