# Wasm interpreter on powdr-wasm

This baseline uses **wasmi 0.47.2 to interpret the original A → B → C Wasm apps**
and proves the interpreter's execution with powdr-wasm's Crush compiler/circuits.
It shares the STF journal and policy with the native/rWasm cases. It receives only
original input; no response tape, expected output or completed trace enters the guest.

Wasmi validates and translates the embedded original Wasm inside the proving guest.
The runtime adds an export of memory 0 for wasmi's safe host API; all original
instruction, data and initializer section bytes are preserved. Original code hashes
are checked before adding that metadata. Floating point is disabled for inner apps.

Storage, nested calls, context, outputs and rollback match the native application
trace. Wasmi has a different fuel schedule: its complete unmodified fuel accounting
is committed in its proof, with a separate expected digest. Cross-engine application
comparison normalizes only fuel fields (including nested call budgets). It never
substitutes rWasm fuel values into the Wasmi proof. The fixture archives both sets.

The guest uses the `wasmi` feature of the shared Wasm guest crate. Its I/O wrapper's
`BENCH_INPUT` contains length-prefixed postcard input in committed initial
memory; `BENCH_OUTPUT` holds the computed 32-byte STF digest. The adapter replaces
the startup's final HALT with sixteen normal Crush load/reveal instructions and
HALT. This publishes the computed bytes through existing constrained instructions.
It does not change the compiler, interpreter, AIRs or proving protocol.

The adapter uses `GenericSdk<BabyBearPoseidon2CpuEngine, CrushCpuBuilder>` and the
standard full `Sdk::prove` recursive compression pipeline. Setup/keygen are timed
separately. The independent verifier recompiles approved Wasm, reconstructs the
expected initial memory/baseline, strictly decodes the receipt, verifies the proof
and checks the 32-byte public digest. It never executes the apps. The host-only
`prepare-powdr-wasmi` command serializes the original typed input and expected digest;
the latter is used only by the verifier and is never placed in guest memory.

```sh
RUSTC_WRAPPER= make build-stf-powdr-emulation POWDR_CHECKOUT=/path/to/powdr-wasm
target/release/stf-rwasm-emulation-host prepare-powdr-wasmi \
  artifacts/stf-emulation/emulation-wasmi.wasm artifacts/stf-emulation/fixture-wasmi
RAYON_NUM_THREADS=8 artifacts/stf-emulation/powdr/powdr-wasm bench-stf prove \
  artifacts/stf-emulation/emulation-wasmi.wasm artifacts/stf-emulation/fixture-wasmi
RAYON_NUM_THREADS=8 artifacts/stf-emulation/powdr/powdr-wasm bench-stf verify \
  artifacts/stf-emulation/emulation-wasmi.wasm artifacts/stf-emulation/fixture-wasmi
RUSTC_WRAPPER= make bench-interpreters POWDR_CHECKOUT=/path/to/powdr-wasm
```

Use `execute` instead of `prove` for separate execution-only diagnostics. The
comparison runs three sequential samples on eight CPU workers by default, verifies
every receipt in a fresh process and rejects changed caller/transaction/output
expectations, altered proof bytes and appended bytes on every interpreter path.

Pinned powdr-wasm revision: `7c246ef25945140b629f5f03da6d4ba97977f53c`, using its
OpenVM `v2.0.0-beta.2-powdr.1` fork. App parameters use the upstream 100-bit
constructor at height 2^20. Its backend, memory configuration and recursive verifier
configuration cap each physical segment at that same trace height; larger runs split
into multiple segments. Its backend and recursive verifier
circuits differ from our OpenVM v2.1.0 paths. All interpreter guests use software
SHA and enforce inner app fuel; the trusted outer interpreter has no extra fuel
metering. Autoprecompiles and GPU are disabled. This measures the standard Wasm
extension, rather than automatically generated precompiles.

The shared [powdr builder](../../powdr-app/prepare.py) preserves the upstream lockfile
and installs only owned CLI adapters. It uses one compilation worker for stable
builtin numbering across fresh verification processes; proving uses the requested
Rayon pool. Its fingerprint and separate binary are saved under
`artifacts/stf-emulation/powdr/`. Use `--skip-powdr` with `compare-vms.py` to run
the previous four paths without this optional backend.

For backend isolation, `--powdr-rwasm-control` also measures the same canonical
rWasm interpreter compiled to Wasm on powdr, retaining identical rWasm fuel and
output digest. Its guest is `emulation-powdr.wasm` (the `powdr` feature). This is an
optional control and is distinct from the requested original-Wasm/wasmi row.
