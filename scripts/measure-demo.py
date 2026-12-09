#!/usr/bin/env python3
"""Measure a prebuilt demo process on macOS/Linux, without including Cargo builds."""

import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time


root = Path(__file__).resolve().parents[1]
output = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/demo")
if not output.is_absolute():
    output = root / output
binary = root / "target/release/rwasm-openvm"
if sys.platform not in ("darwin", "linux"):
    raise SystemExit("RSS measurement supports macOS/Linux; use cargo run --release -- demo directly")
if not binary.is_file():
    raise SystemExit("Run cargo build --release --locked first")

start = time.perf_counter()
subprocess.run([str(binary), "demo", str(output)], check=True, stdout=subprocess.DEVNULL)
elapsed = time.perf_counter() - start
peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
if sys.platform == "linux":
    peak_rss *= 1024  # macOS reports bytes; Linux reports KiB.

fingerprint = hashlib.sha256()
paths = [root / name for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")]
for pattern in ("crates/**/*.rs", "crates/*/Cargo.toml", "fixtures/*.wat", "scripts/*.py"):
    paths.extend(root.glob(pattern))
for path in sorted(paths):
    data = path.read_bytes()
    fingerprint.update(str(path.relative_to(root)).encode() + b"\0")
    fingerprint.update(len(data).to_bytes(8, "little"))
    fingerprint.update(data)

report_path = output / "report.json"
report = json.loads(report_path.read_text())
report["process"] = {
    "wall_ms": elapsed * 1000,
    "peak_rss_bytes": peak_rss,
    "includes": "demo compilation, reference execution, keygen, proving, verification and serialization; excludes Cargo build",
}
report["source_sha256"] = fingerprint.hexdigest()
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
