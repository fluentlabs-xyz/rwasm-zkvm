#!/usr/bin/env python3
"""Probe the pinned native-SP1 fork without changing circuits or claiming matched statements."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time

PIN = "6582b0c32b65f4f94a96158a6b15097dabd2eb3b"
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkout", type=Path, required=True)
parser.add_argument("--output", type=Path, default=ROOT / "artifacts/sp1-native")
parser.add_argument("--counts", type=int, nargs="+", default=[1, 32, 256, 512])
parser.add_argument("--modes", nargs="+", choices=["raw", "compiled", "fueled"], default=["raw", "compiled", "fueled"])
parser.add_argument("--repetitions", type=int, default=3)
parser.add_argument("--warmups", type=int, default=1)
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--timeout", type=int, default=300)
args = parser.parse_args()
if args.repetitions < 1 or args.warmups < 0 or args.threads < 1 or args.timeout < 1:
    parser.error("invalid repetition, warmup, thread or timeout count")
if any(count < 1 or count > 512 for count in args.counts):
    parser.error("counts must be in 1..512")
if sys.platform not in ("darwin", "linux"):
    parser.error("per-process RSS requires macOS/Linux")
args.checkout = args.checkout.resolve()
args.output = args.output.resolve()
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip()
if revision != PIN:
    parser.error("checkout must be at " + PIN)
if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=args.checkout):
    parser.error("tracked files in fork must be clean; no circuit patches permitted")
binary = args.checkout / "target/release/examples/native_bench"
adapter = ROOT / "benchmarks/sp1-native/native_bench.rs"
installed = args.checkout / "crates/rwasm/machine/examples/native_bench.rs"
if not binary.is_file() or not installed.is_file() or installed.read_bytes() != adapter.read_bytes():
    parser.error("copy and build the adapter first; see benchmarks/sp1-native/README.md")
smoke = args.checkout / "target/release/examples/upstream_smoke"
smoke_source = ROOT / "benchmarks/sp1-native/upstream_smoke.rs"
if not smoke.is_file() or (args.checkout / "crates/rwasm/machine/examples/upstream_smoke.rs").read_bytes() != smoke_source.read_bytes():
    parser.error("copy and build upstream_smoke first")
if any(mode != "raw" for mode in args.modes) and not shutil.which("wat2wasm"):
    parser.error("wat2wasm is required for compiled/fueled probes")
args.output.mkdir(parents=True, exist_ok=True)
environment = os.environ.copy()
environment.update(RAYON_NUM_THREADS=str(args.threads), TOKIO_WORKER_THREADS=str(args.threads))
controls = []
for name in ("const", "alu"):
    log_path = args.output / f"upstream-{name}.log"
    print("Running upstream " + name + " control", flush=True)
    with log_path.open("w") as log:
        try:
            result = subprocess.run([str(smoke), name], cwd=args.checkout, env=environment,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            returncode = -9
    contents = log_path.read_text()
    controls.append({"name": name, "returncode": returncode,
                     "proof_verified": returncode == 0 and f"upstream {name} smoke proof verified" in contents,
                     "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
                     "log_tail": contents[-2500:]})
samples = []
for mode in args.modes:
    for count in args.counts:
        expected = (17 + 25 * count) & 0xFFFFFFFF
        workload = str(count)
        wasm_hash = None
        if mode != "raw":
            # Legacy Executor starts at pc=0 with an empty stack. A no-argument
            # wrapper embeds the same public constants, rather than injecting
            # an unauthenticated initial stack or rewriting absolute call PCs.
            wat = args.output / f"add-chain-{count}-wrapper.wat"
            wasm = wat.with_suffix(".wasm")
            wat.write_text('(module (func (export "main") (result i32) (local i32 i32)\n'
                           'i32.const 17 local.set 0 i32.const 25 local.set 1\n' +
                           'local.get 0 local.get 1 i32.add local.set 0\n' * count +
                           'local.get 0))\n')
            subprocess.run(["wat2wasm", str(wat), "-o", str(wasm)], check=True)
            workload = str(wasm)
            wasm_hash = hashlib.sha256(wasm.read_bytes()).hexdigest()
        for repetition in range(-args.warmups, args.repetitions):
            label = f"{mode}-{count}-{repetition}"
            report_path = args.output / (label + ".json")
            proof_path = args.output / (label + ".bin")
            log_path = args.output / (label + ".log")
            for stale in (report_path, proof_path):
                if stale.exists():
                    stale.unlink()
            print("Running " + label, flush=True)
            with log_path.open("w") as log:
                started = time.perf_counter()
                process = subprocess.Popen([str(binary), mode, workload, str(expected), str(report_path), str(proof_path)],
                                           cwd=args.checkout, env=environment, stdout=log, stderr=subprocess.STDOUT)
                timer = threading.Timer(args.timeout, process.kill)
                timer.start()
                try:
                    _, status, usage = os.wait4(process.pid, 0)
                    process.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
                finally:
                    timer.cancel()
                elapsed_ms = (time.perf_counter() - started) * 1000
            if process.returncode == 0:
                report = json.loads(report_path.read_text())
                if report["execution_result"] != expected or not report["proof_verified"]:
                    raise SystemExit("invalid successful report: " + label)
            else:
                report = json.loads(report_path.read_text()) if report_path.exists() else {}
                report.update(proof_verified=False, failure_tail=log_path.read_text()[-5000:])
            report.update(mode=mode, guest_additions=count, expected_result=expected,
                          repetition=repetition, warmup=repetition < 0, returncode=process.returncode,
                          wall_ms=elapsed_ms, peak_rss_bytes=usage.ru_maxrss * (1024 if sys.platform == "linux" else 1),
                          workload_sha256=wasm_hash, log_sha256=hashlib.sha256(log_path.read_bytes()).hexdigest())
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            samples.append(report)
            if process.returncode:
                print(f"Failed {label}: {report['failure_tail'][-800:]}", flush=True)
                # Never summarize time-to-failure as proof performance.
                break

summary = {"schema": "rwasm-zkvm/native-fork-comparison/v1", "revision": PIN,
           "host": {"os": sys.platform, "arch": os.uname().machine},
           "threads_requested": args.threads, "repetitions": args.repetitions, "warmups": args.warmups,
           "scope": "legacy native AIR diagnostics; public result/fuel statement differs from OpenVM benchmark",
           "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
           "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
           "smoke_source_sha256": hashlib.sha256(smoke_source.read_bytes()).hexdigest(),
           "smoke_binary_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest(),
           "cargo_lock_sha256": hashlib.sha256((args.checkout / "Cargo.lock").read_bytes()).hexdigest(),
           "controls": controls, "samples": samples, "rows": []}
for mode in args.modes:
    for count in args.counts:
        measured = [sample for sample in samples if sample["mode"] == mode and sample["guest_additions"] == count
                    and not sample["warmup"] and sample["proof_verified"]]
        row = {"mode": mode, "guest_additions": count, "verified_measured_samples": len(measured)}
        if len(measured) == args.repetitions:
            for key in ("proving_ms", "verification_ms", "receipt_bytes", "wall_ms", "peak_rss_bytes"):
                values = [sample[key] for sample in measured]
                row[key] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
        summary["rows"].append(row)
(args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Saved " + str(args.output / "summary.json"))
