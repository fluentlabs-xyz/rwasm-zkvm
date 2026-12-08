#!/usr/bin/env python3
"""Build unchanged upstream Fluentbase applications from the pinned SDK checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
APPS = ("checkmate", "sha256", "keccak")


def run(args, capture=False):
    return subprocess.run([str(x) for x in args], cwd=ROOT, check=True,
                          stdout=subprocess.PIPE if capture else None, universal_newlines=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # This guest workspace already pins the SDK Git revision and dependency lockfile.
    metadata = json.loads(run([
        "cargo", "metadata", "--locked", "--format-version", "1",
        "--filter-platform", "wasm32-unknown-unknown", "--manifest-path",
        ROOT / "examples/fluentbase-hello-world/Cargo.toml",
    ], capture=True).stdout)
    sdk = next(p for p in metadata["packages"] if p["name"] == "fluentbase-sdk")
    revision = sdk["source"].rsplit("#", 1)[1]
    source = Path(sdk["manifest_path"]).parents[2]
    if run(["git", "-C", source, "rev-parse", "HEAD"], capture=True).stdout.strip() != revision:
        raise RuntimeError("SDK source checkout disagrees with Cargo's pinned revision")
    run(["git", "-C", source, "diff", "--exit-code", "HEAD", "--"], capture=True)
    lock = source / "examples/Cargo.lock"
    lock_hash = digest(lock)
    context_source = (source / "crates/sdk/src/types/context.rs").read_text()
    context_impl = context_source.split("impl SharedContextInputV1 {", 1)[1]
    header = re.search(r"pub const SIZE: usize = ([0-9_]+);", context_impl)
    if header is None:
        raise RuntimeError("cannot determine the pinned SharedContextInputV1 header size")
    header_bytes = int(header.group(1).replace("_", ""))
    target = ROOT / "target/fluentbase-apps"
    command = ["cargo", "build", "--locked", "--release", "--no-default-features",
               "--target", "wasm32-unknown-unknown", "--target-dir", target,
               "--manifest-path", source / "examples/Cargo.toml"]
    for app in APPS:
        command.extend(["-p", "fluentbase-examples-" + app])
    start = time.monotonic()
    run(command)
    if digest(lock) != lock_hash:
        raise RuntimeError("upstream example lockfile changed during the build")
    apps = {}
    for app in APPS:
        binary = out / (app + ".wasm")
        shutil.copyfile(target / "wasm32-unknown-unknown/release" /
                        ("fluentbase_examples_" + app + ".wasm"), binary)
        apps[app] = {"wasm": str(binary), "wasm_bytes": binary.stat().st_size,
                     "wasm_sha256": digest(binary),
                     "source_sha256": digest(source / "examples" / app / "lib.rs"),
                     "manifest_sha256": digest(source / "examples" / app / "Cargo.toml")}
    report = {"source_revision": revision, "upstream_lock_sha256": lock_hash,
              "shared_context_header_bytes": header_bytes,
              "rustc": run(["rustc", "--version"], capture=True).stdout.strip(),
              "target": "wasm32-unknown-unknown", "upstream_sources_unchanged": True,
              "build_ms": (time.monotonic() - start) * 1000, "apps": apps}
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
