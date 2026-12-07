#!/usr/bin/env python3
"""Build a pinned Fluentbase SDK app and prove/verify its binary Wasm."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "examples/fluentbase-hello-world"
FUEL = 100_000
EXPECTED = b"Hello, World!"


def run(args, capture=False):
    return subprocess.run(
        [str(arg) for arg in args], cwd=ROOT, check=True,
        stdout=subprocess.PIPE if capture else None, universal_newlines=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/fluentbase-hello-world")
    parser.add_argument("--zkvm", type=Path, help="Use an existing zkVM CLI instead of building it")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    guest_target = ROOT / "target/fluentbase-hello-world"
    run(["cargo", "build", "--release", "--locked", "--target", "wasm32-unknown-unknown",
         "--manifest-path", APP / "Cargo.toml", "--target-dir", guest_target])
    if args.zkvm is None:
        run(["cargo", "build", "--release", "--locked", "--bin", "rwasm-openvm"])
    zkvm = args.zkvm.resolve() if args.zkvm else ROOT / "target/release/rwasm-openvm"
    wasm = out / "hello-world.wasm"
    shutil.copyfile(guest_target / "wasm32-unknown-unknown/release/fluentbase_hello_world.wasm", wasm)
    context = out / "context.json"
    shutil.copyfile(APP / "context.json", context)
    receipt = out / "receipt.bin"
    invocation = [wasm, "main", str(FUEL), context, receipt]
    started = time.monotonic()
    proved = json.loads(run([zkvm, "prove-fluent"] + invocation, capture=True).stdout)
    proof_process_ms = (time.monotonic() - started) * 1000
    # A separate process reconstructs the program, invocation and verifier configuration.
    verified = json.loads(run([zkvm, "verify-fluent"] + invocation, capture=True).stdout)
    if not verified.get("verified") or verified["outcome"] != proved["outcome"]:
        raise RuntimeError("fresh-process verification disagrees with the prover")
    outcome = verified["outcome"]
    if (bytes(outcome["output"]) != EXPECTED or outcome["exit_code"] != 0
            or outcome["execution"]["trap"] is not None):
        raise RuntimeError("hello-world application did not return the expected output")
    report = {
        "schema": "rwasm-openvm/fluentbase-hello-world/v1",
        "entrypoint": "main", "fuel_limit": FUEL,
        "wasm_sha256": hashlib.sha256(wasm.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256((APP / "src/lib.rs").read_bytes()).hexdigest(),
        "guest_lock_sha256": hashlib.sha256((APP / "Cargo.lock").read_bytes()).hexdigest(),
        "output_utf8": EXPECTED.decode(), "outcome": outcome,
        "verified_in_separate_process": True,
        "proof_process_ms": proof_process_ms,
        "verification_ms": verified["verification_ms"],
        "metrics": proved["metrics"],
        "wasm_bytes": wasm.stat().st_size,
        "receipt_bytes": receipt.stat().st_size,
    }
    for name, data in [("proof.json", proved), ("verification.json", verified), ("report.json", report)]:
        (out / name).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
