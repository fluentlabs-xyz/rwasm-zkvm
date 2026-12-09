#!/usr/bin/env python3
"""Serial local CPU benchmarks. Build backends/guest before running; no network prover."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

from benchmark_workloads import SP1_COUNTS, add_chain

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repetitions", type=int, default=3)
parser.add_argument("--warmups", type=int, default=1)
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--counts", type=int, nargs="+", default=[1, 32, 256, 512])
parser.add_argument("--output", default="artifacts/comparison")
parser.add_argument("--sp1-binary")
parser.add_argument("--sp1-elf")
parser.add_argument("--timeout", type=int, default=300, help="per-process timeout in seconds")
parser.add_argument("--summarize-only", action="store_true", help="aggregate saved samples without rerunning proofs")
parser.add_argument("--host-cpu", help="optional measured CPU model")
parser.add_argument("--host-memory-bytes", type=int, help="optional measured physical RAM")
args = parser.parse_args()
if args.repetitions < 1 or args.warmups < 0 or args.threads < 1:
    parser.error("repetitions/threads must be positive; warmups must be nonnegative")
if any(count < 1 or count > 512 for count in args.counts):
    parser.error("counts must be in 1..512 for the current bounded subset")
if bool(args.sp1_binary) != bool(args.sp1_elf):
    parser.error("provide both --sp1-binary and --sp1-elf")
if args.sp1_binary and any(count not in SP1_COUNTS for count in args.counts):
    parser.error("SP1 runs require an allowlisted workload size: " + str(SP1_COUNTS))
if sys.platform not in ("darwin", "linux"):
    parser.error("per-process RSS collection requires macOS/Linux")


def resolve(path):
    value = Path(path)
    return value if value.is_absolute() else root / value


output = resolve(args.output)
output.mkdir(parents=True, exist_ok=True)
native = root / "target/release/rwasm-native-bench"
backends = [("openvm-native", [str(native)])]
if args.sp1_binary:
    backends.append(("sp1-interpreter", [str(resolve(args.sp1_binary)), str(resolve(args.sp1_elf))]))
for _, command in backends:
    for path in command:
        if not args.summarize_only and not Path(path).is_file():
            parser.error(f"build prerequisite first: {path}")


def host_value(name):
    if sys.platform != "darwin":
        return None
    result = subprocess.run(["sysctl", "-n", name], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, universal_newlines=True)
    return result.stdout.strip() if result.returncode == 0 else None

def source_fingerprint():
    fingerprint = hashlib.sha256()
    source_paths = []
    for pattern in ("crates/**/*.rs", "crates/*/Cargo.toml", "scripts/*.py", "benchmarks/scripts/*.py", "benchmarks/native/**/*.rs", "benchmarks/native/Cargo.toml", "Cargo.*", "rust-toolchain.toml",
                    "benchmarks/sp1/*/Cargo.*", "benchmarks/sp1/*/src/*.rs"):
        source_paths.extend(root.glob(pattern))
    for path in sorted(source_paths):
        data = path.read_bytes()
        fingerprint.update(str(path.relative_to(root)).encode() + b"\0")
        fingerprint.update(len(data).to_bytes(8, "little"))
        fingerprint.update(data)
    return fingerprint.hexdigest()

metadata_path = output / "run.json"
if args.summarize_only:
    metadata = json.loads(metadata_path.read_text())
    if (metadata["counts"] != args.counts or metadata["repetitions"] != args.repetitions
            or metadata["warmups"] != args.warmups or metadata["threads_requested"] != args.threads):
        parser.error("summary arguments must match run.json")
else:
    memory = host_value("hw.memsize")
    metadata = {"source_sha256": source_fingerprint(),
                "measured_at_utc": datetime.now(timezone.utc).isoformat(),
                "counts": args.counts, "repetitions": args.repetitions,
                "warmups": args.warmups, "threads_requested": args.threads,
                "host": {"os": sys.platform, "arch": os.uname().machine,
                         "cpu": args.host_cpu or host_value("machdep.cpu.brand_string"),
                         "memory_bytes": args.host_memory_bytes or (int(memory) if memory else None)},
                "artifacts_sha256": {str(Path(path).relative_to(root)): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                     for _, command in backends for path in command}}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
if args.host_cpu:
    metadata["host"]["cpu"] = args.host_cpu
if args.host_memory_bytes:
    metadata["host"]["memory_bytes"] = args.host_memory_bytes
metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

environment = os.environ.copy()
environment["RAYON_NUM_THREADS"] = str(args.threads)
environment["TOKIO_WORKER_THREADS"] = str(args.threads)
records = []
expected_outcomes = {}
if args.summarize_only:
    for count in args.counts:
        expected = None
        workload_hash = hashlib.sha256((output / f"add-chain-{count}.wat").read_bytes()).hexdigest()
        for repetition in range(-args.warmups, args.repetitions):
            for backend, _ in backends:
                report = json.loads((output / f"{backend}-{count}-{repetition}.json").read_text())
                if not (report["canonical_reference_matches"] and report["backend"] == backend
                        and report["guest_additions"] == count and report["repetition"] == repetition
                        and report["warmup"] == (repetition < 0)
                        and report["threads_requested"] == args.threads
                        and report["workload_sha256"] == workload_hash):
                    raise SystemExit("saved sample does not match run configuration")
                if report["outcome"]["result"] != (17 + 25 * count) & 0xFFFFFFFF or report["outcome"]["trap"] is not None:
                    raise SystemExit("invalid saved outcome")
                if expected is not None and report["outcome"] != expected:
                    raise SystemExit("saved backend outcomes/fuel disagree")
                expected = report["outcome"]
                records.append(report)
else:
    for count in args.counts:
        workload = output / f"add-chain-{count}.wat"
        workload.write_text(add_chain(count))
        workload_hash = hashlib.sha256(workload.read_bytes()).hexdigest()
        for repetition in range(-args.warmups, args.repetitions):
            for backend, command in backends:
                label = f"{backend}-{count}-{repetition}"
                report_path = output / f"{label}.json"
                receipt_path = output / f"{label}.bin"
                log_path = output / f"{label}.log"
                invocation = command + [str(workload), "main", "1000000", str(report_path), str(receipt_path), "17", "25"]
                print(f"Running {label}", flush=True)
                with log_path.open("w") as log:
                    started = time.perf_counter()
                    process = subprocess.Popen(invocation, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
                    timer = threading.Timer(args.timeout, process.kill)
                    timer.start()
                    try:
                        _, status, usage = os.wait4(process.pid, 0)
                        process.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
                    finally:
                        timer.cancel()
                    elapsed_ms = (time.perf_counter() - started) * 1000
                if process.returncode:
                    raise SystemExit(f"{label} failed ({process.returncode}); see {log_path}\n{log_path.read_text()[-4000:]}")
                report = json.loads(report_path.read_text())
                expected = (17 + 25 * count) & 0xFFFFFFFF
                if report["outcome"]["result"] != expected or report["outcome"]["trap"] is not None:
                    raise SystemExit(f"incorrect benchmark outcome: {label}")
                if count in expected_outcomes and report["outcome"] != expected_outcomes[count]:
                    raise SystemExit(f"result/status/fuel differ between backends: {label}")
                expected_outcomes[count] = report["outcome"]
                peak_rss = usage.ru_maxrss * (1024 if sys.platform == "linux" else 1)
                report.update({"workload": f"add-chain-{count}", "workload_sha256": workload_hash,
                               "guest_additions": count, "repetition": repetition, "warmup": repetition < 0,
                               "threads_requested": args.threads, "wall_ms": elapsed_ms,
                               "peak_rss_bytes": peak_rss})
                report["online_ms"] = report.get("preparation_ms", 0) + report["proving_ms"] + report["verification_ms"]
                report_path.write_text(json.dumps(report, indent=2) + "\n")
                records.append(report)

summary = {"schema": "rwasm-zkvm/comparison/v1", "host": metadata["host"],
           "measured_at_utc": metadata["measured_at_utc"],
           "threads_requested": args.threads, "repetitions": args.repetitions, "warmups": args.warmups,
           "proof_stage": "unaggregated CPU execution proofs; no recursion or settlement wrapper",
           "parameter_policy": "pinned upstream default configurations; assumptions and parameters differ",
           "rows": [], "samples": records}
summary["source_sha256"] = metadata["source_sha256"]
summary["artifacts_sha256"] = metadata["artifacts_sha256"]
summary["aggregation_source_sha256"] = source_fingerprint()
summary["summary_regenerated"] = args.summarize_only
for count in args.counts:
    for backend, _ in backends:
        samples = [r for r in records if r["backend"] == backend and r["guest_additions"] == count and not r["warmup"]]
        row = {"backend": backend, "guest_additions": count, "outcome": samples[0]["outcome"]}
        for key in ("proving_ms", "verification_ms", "online_ms", "receipt_bytes", "peak_rss_bytes", "wall_ms"):
            values = [sample[key] for sample in samples]
            row[key] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
        summary["rows"].append(row)
(output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
for row in summary["rows"]:
    print(f"{row['backend']:16} adds={row['guest_additions']:3} prove={row['proving_ms']['median']:.1f}ms "
          f"verify={row['verification_ms']['median']:.1f}ms bytes={row['receipt_bytes']['median']:.0f} "
          f"RSS={row['peak_rss_bytes']['median']/1e9:.2f}GB")
print(f"Saved {output / 'summary.json'}")
