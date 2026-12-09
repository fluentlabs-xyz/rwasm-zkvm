# Application imports

Tracking: [FLU-1830](https://linear.app/fluentlabs-xyz/issue/FLU-1830/integrate-fluentbase-syscalls-and-cryptographic-chips), with FLU-1848 through FLU-1855 covering basic ABI, hashes, fields, curves, integers, continuations, state and conformance.

The fresh-frame profile implements 46 of the 48 active `fluentbase_v1preview` imports: all 13 basic imports and all 33 crypto imports. This fresh-frame profile rejects both suspension imports even if unreachable. The separate [stateless bundle profile](../guides/stateless-exec.md) additionally supports completed synchronous `_exec` calls with authenticated child proofs. The stateless and whole-frame profiles keep rejecting `_resume`. The [continuation profile](../guides/continuations.md) adds interruption proofs and root-owned resume handles; app `_resume` imports link to a deterministic `RootCallOnly` guard in that profile. No Rust rWasm interpreter runs in the proof and no host routine supplies an unchecked crypto result. Crypto uses stock RV32 chips; continuations adapt the deferred proof-verification circuit.

## Pins and compilation profile

The `syscall.rs` module directly uses `fluentbase-types` for syscall identifiers, canonical import signatures, fuel recipes and exit-code normalization. The dependency is pinned to [Fluentbase revision 2a0687b](https://github.com/fluentlabs-xyz/fluentbase/tree/2a0687b2a5ea09a086e9e04d910b8425174630ab), particularly `crates/types/{import_linker,sys_func_idx,block_fuel,exit_code}.rs` and `crates/runtime/src/syscall_handler/`.

Execution uses this repository's pinned rWasm 0.7.3 revision, not Fluentbase's 0.7.2 dependency. A Cargo patch makes both crates share that exact rWasm revision, so linker entities are reused without type conversion or a duplicated ABI table. The profile uses `CompilationConfig::default()` with bulk and params/locals fuel enabled and `builtins_consume_fuel=true`, plus the shared import fuel recipes. An explicit capability allowlist rejects unsupported imports even when upstream defines them. Entry selection is explicit by export name instead of the SDK's main/deploy state router. The same configuration is reconstructed for canonical reference execution and verification. The ABI domain, Fluentbase revision, canonical artifact, entrypoint and resource limits enter code identity. This is a metered explicit-entry frame profile, not compatibility with every address-dependent, unmetered or system-runtime compilation policy in the node. Those policies and real runtime artifacts need separate integration tests.

`compile_fluent` accepts void or one-i32-result entrypoints with at most 16 i32 parameters. Internal i64 and multi-result functions use the existing general backend. `main` and `deploy` are ordinary explicitly selected exports; `_state` returns the separately committed frame selector. Start functions remain rejected.

## Import coverage

| Group | Imports | Status |
|---|---|---|
| Input | `_read`, `_input_size` | Proved |
| Output/return data | `_write`, `_output_size`, `_read_output`, `_forward_output` | Proved |
| Lifecycle | `_state`, `_exit` | Proved |
| Fuel | `_fuel`, `_charge_fuel` | Proved |
| Debug | `_debug_log` | Bounds/fuel proved; printing disabled |
| Markers | `_enter_unconstrained`, `_exit_unconstrained` | Canonical no-ops; constraints always enabled |
| Keccak | `_keccak256`, `_keccak256_permute` | Proved RV32 software |
| Other hashes | `_sha256`, `_sha256_extend`, `_sha256_compress`, `_blake3` | Proved RV32 software |
| Fields | 12 BN254/BLS12-381 Fp1/Fp2 add/sub/mul imports | Proved RV32 software |
| Curves | 11 Weierstrass and 2 Edwards imports | Proved RV32 software |
| Integers | `_uint256_mul_mod`, `_uint256_x2048_mul` | Proved RV32 software |
| Nested execution | `_exec` | Separate stateless bundle profile; rejected by fresh-frame API |
| Resumption | `_resume` | Root-owned continuation API; applications halt with `RootCallOnly` before pointer reads |

`_poseidon` and `_write_fd` are not active imports in this snapshot. Historical aliases are outside this profile. Fp1/Fp2 are finite-field arithmetic; FPU remains excluded.

## Buffers, exits and fuel

`FluentContext` provides the input bytes, last-call return data, frame state selector and output capacity. Every field is committed, including fields the program does not read. None of them shapes the program: the frame regions are reserved at their full 16 MiB capacity, and the state selector, both buffer lengths and the selected output capacity are committed cells that the imports read inside the proof. Two frames of one module therefore prove the same program commitment. Return data is a public caller-supplied dependency, not an authenticated chain read or proved child result.

The output starts empty. `_write` appends; `_output_size` reports **return-data** length, `_read_output` reads return data, and `_forward_output` appends a return-data slice. Guest pointers are checked against current linear-memory size; private buffers, control cells and crypto scratch are allocated after the complete guest capacity. Zero-length accesses retain endpoint checks. Invalid I/O buffer ranges halt with signed exit code -1007 before guest-pointer checks, matching the host handlers. `_exit` normalizes unknown codes to -1006. Output accumulated before a trap or halt is preserved as a raw frame observation; transaction-level discard/rollback is not implemented.

The outcome records raw canonical traps and a separate signed host exit. `ExecutionHalted` is preserved as a status even though the higher-level rWasm executor translates it into a successful API return. The reference adapter records host halts before that translation. Initialization and invocation are observed through the raw canonical engine; higher-level instance-initialization rollback is outside this frame statement.

`_fuel` observes remaining engine fuel after the compiler-injected import charge. `_charge_fuel` handles both u64 limbs and canonical saturating-consumption behavior at `u64::MAX`; failed charges are atomic. In a fresh context with zero prior runtime consumption and the same initial context/engine fuel limit, the separate manual-charge ledger cannot exceed the engine ledger, so the engine check also implies the runtime-context limit check. Resumed contexts, prior consumed/refunded fuel and different context limits are not accepted by this API.

Input and return data are each limited to 16 MiB. Output capacity defaults to 1 MiB and can be selected from zero through 16 MiB via `max_output_bytes`. These are independent of the Wasm file limit. Output-capacity exhaustion terminates OpenVM with failure and produces no receipt; it does not invent a canonical rWasm trap or truncate output. All existing module/memory/native-code/execution service budgets still apply.

## Output authentication

`FluentProver` has its own locally constructed fixed circuit profile with 64 public bytes. The pure `CpuProver` retains its original 32-byte profile and rejects Fluentbase programs.

| Public bytes | Meaning |
|---|---|
| 0–23 | Existing result, raw trap status, consumed and remaining fuel |
| 24–27 | Signed host exit code, little endian; zero before a host exit |
| 28–31 | Output byte length, little endian |
| 32–63 | Ethereum Keccak-256 of the complete output buffer |

The generated program computes the output digest through proved RV32 operations before termination. The receipt carries the output bytes; verification checks their length and digest against authenticated public values, under Keccak collision resistance. A native preflight execution recovers output bytes for receipt serialization. It is not trusted by verification, and its time is included in `preparation_ms`; `proving_ms` covers the actual execution/trace/proof pass. Diagnostic guest-memory snapshots are not additional public claims.

Keccak-f[1600] uses 25 little-endian 64-bit lanes represented as 50 u32 limbs. All rounds, rotations, absorption, Ethereum domain padding (0x01/0x80), stores and output hashing are emitted instructions. The full-hash syscall reads the entire input before writing output, preserving overlapping buffers. Raw permutation accepts unaligned guest pointers. This is a correctness baseline; a compatible OpenVM Keccak chip is a future optimization, and no comparative speedup is claimed.

## Crypto semantics and native arithmetic

SHA-256 supports full padded messages and the raw little-endian schedule interfaces. `_sha256_extend` reads 64 bytes and writes 256 bytes. `_sha256_compress` consumes all 64 supplied schedule words, including arbitrary schedules that are not an expansion of the first 16 words. Input reads precede destination writes, including overlapping buffers. BLAKE3 implements unkeyed hashing with 64-byte blocks, 1,024-byte chunks, chunk counters, a chaining-value stack, parent compression and the final ROOT domain. It does not substitute a single-block digest for tree hashing.

Field and curve arithmetic uses protected radix-2^16 limbs. Montgomery multiplication handles fixed odd primes; every multiply/add accumulator fits a native u32. Inversion uses binary extended GCD with modular coefficient updates, retaining the canonical zero-inverse behavior. Square-root exponentiation, root checks and sign selection execute inside the proof. Field addition and multiplication accept the same noncanonical operands as the frozen ABI. Subtraction checks the original `a + p < b` error condition before reduction. Fp2 multiplication uses `u² = -1` and preserves the two destination writes and their alias behavior.

Raw Weierstrass add/double preserve accepted off-curve arithmetic and zero-denominator formulas, check coordinates against the modulus, and reject equal points in add. Edwards addition preserves its acceptance of noncanonical coordinates. Decompression checks roots and sign arguments, preserves the source bytes in the second output coordinate, and matches BLS compression/infinity flags and lexicographic sign selection. It adds no subgroup check absent from the frozen handler. Source-offset calculation also preserves the pinned 64-bit release host's signed-pointer addition, including wraparound; tests cover source-read, malformed-argument and destination-write error precedence.

The integer imports use schoolbook multiplication and constrained binary long division for arbitrary moduli, including even moduli and modulus one. `_uint256_mul_mod` treats zero modulus as wrapping multiplication modulo 2^256. `_uint256_x2048_mul` writes the low 256 bytes before checking/writing the high 32 bytes, preserving the low write if the high destination traps.

All helper arguments, working limbs and native return cells occupy the checked 16 KiB crypto region beyond guest-memory capacity. Generated helpers share code without consuming canonical guest call frames. Standard parameters and the frozen ABI table live in `crates/zkvm/src/syscall/crypto_params.rs`; independent host oracles live in `crypto_reference.rs`. Host SHA/BLAKE3, BigUint, k256, p256 and AMCL routines are used only for reference execution, not as proof witnesses or fallbacks. The lowerer derives constants from public prime parameters, never from guest operands.

Crypto loops can execute many native instructions per canonical host call. Native chip acceleration remains separate work; square-root/decompression workloads are particularly expensive in this software baseline. This is functional coverage and proof conformance, not a production performance claim.

The expanded profile uses ABI domain `fluentbase_v1preview/openvm/metered-sdk/fresh-frame/v2`. Regenerate Fluentbase receipts made with v1. The 64-byte public layout and fixed RV32 proof circuit remain the same; code identity binds the new ABI and lowered executable.

## Run

```sh
mkdir -p artifacts/fluent
cargo run --release --locked -- prove-fluent fixtures/fluent-keccak.wat main 100000 fixtures/fluent-context.json artifacts/fluent/receipt.bin
cargo run --release --locked -- verify-fluent fixtures/fluent-keccak.wat main 100000 fixtures/fluent-context.json artifacts/fluent/receipt.bin
```

The fixture hashes `abc`, writes its 32-byte digest and exits successfully. `--limits limits.json` may immediately follow either command. The JSON context is a verifier-selected invocation input; it is never adopted from the receipt.

```sh
cargo test --release --locked --test fluent --test fluent_cli --test crypto
make crypto-full
make build
make clippy
make test
make fmt
```

The tests compare outcomes and complete diagnostic memory against independent canonical execution with a port of the frozen host handlers. They cover fuel/OOG, full-width manual charges, signed exits, I/O error precedence, append/forward behavior, service rejection, hash padding/tree boundaries, arbitrary SHA schedules, field/curve operands, noncanonical values, signs, flags, aliases, partial writes, unaligned memory, tail calls, real proofs and altered statements/claims.

The standard suite proves representative crypto successes and errors. `make crypto-full` additionally proves and verifies a successful case for every one of the 33 crypto imports and rejects a changed output for each. Its ignored artifact `artifacts/crypto/import-proofs.json` records a source fingerprint, per-import proof metrics and completion count. These timings are not isolated benchmarks; the report's `verification_ms` includes the test's canonical-reference comparison as well as verification. This matrix is representative proof coverage, not exhaustive coverage of every input or a soundness audit. The stateless `_exec` bundle has its own real-proof and differential tests. Full interruption/resumption, production runtime-profile integration, storage/state authentication and rollback remain separate tasks.

The [2026-12-07 validation record](../benchmarks/2026-12-07-crypto-macos-arm64.json) contains all 33 successful proof cases, their source fingerprint and per-import trace/proof costs. A separate mixed-workload execution test switches primes, limb widths and hash algorithms within one invocation to check shared scratch and helper reuse. The record was collected concurrently with regression tests and does not establish isolated throughput or a speedup over another zkVM.
