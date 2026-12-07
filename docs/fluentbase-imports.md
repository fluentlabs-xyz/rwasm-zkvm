# Fluentbase imports

Tracking: [FLU-1830](https://linear.app/fluentlabs-xyz/issue/FLU-1830/integrate-fluentbase-syscalls-and-cryptographic-chips), with FLU-1848 through FLU-1855 covering basic ABI, hashes, fields, curves, integers, continuations, state and conformance.

This first milestone implements 15 of the 48 active `fluentbase_v1preview` imports: all 13 basic imports and both Keccak imports. Unsupported imports are rejected even if unreachable. No Rust rWasm interpreter runs in the proof, no host routine supplies an unchecked crypto result, and no custom AIR has been added.

## Pins and compilation profile

The ABI, identifiers, exit-code normalization and import fuel recipes are ported from [Fluentbase revision 2a0687b](https://github.com/fluentlabs-xyz/fluentbase/tree/2a0687b2a5ea09a086e9e04d910b8425174630ab), particularly `crates/types/{import_linker,sys_func_idx,block_fuel,exit_code}.rs` and `crates/runtime/src/syscall_handler/`.

Execution uses this repository's pinned rWasm 0.7.3 revision, not Fluentbase's 0.7.2 dependency. The new profile uses `CompilationConfig::default()` with bulk and params/locals fuel enabled and `builtins_consume_fuel=true`, plus the frozen import fuel recipes. Entry selection is explicit by export name instead of the SDK's main/deploy state router. The same configuration is reconstructed for canonical reference execution and verification. The ABI domain, Fluentbase revision, canonical artifact, entrypoint and resource limits enter code identity. This is a metered explicit-entry frame profile, not compatibility with every address-dependent, unmetered or system-runtime compilation policy in the node. Those policies and real runtime artifacts need separate integration tests.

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
| Other hashes | `_sha256`, `_sha256_extend`, `_sha256_compress`, `_blake3` | Rejected; FLU-1849 |
| Fields | 12 BN254/BLS12-381 Fp1/Fp2 add/sub/mul imports | Rejected; FLU-1850 |
| Curves | 11 Weierstrass and 2 Edwards imports | Rejected; FLU-1851 |
| Integers | `_uint256_mul_mod`, `_uint256_x2048_mul` | Rejected; FLU-1852 |
| Suspension | `_exec`, `_resume` | Rejected; FLU-1853 |

`_poseidon` and `_write_fd` are not active imports in this snapshot. Historical aliases are outside this profile. Fp1/Fp2 are finite-field arithmetic; FPU remains excluded.

## Buffers, exits and fuel

`FluentContext` provides the input bytes, last-call return data, frame state selector and output capacity. Every field is committed, including fields the program does not read. Return data is a public caller-supplied dependency, not an authenticated chain read or proved child result.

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

## Run

```sh
mkdir -p artifacts/fluent
cargo run --release --locked -- prove-fluent fixtures/fluent-keccak.wat main 100000 fixtures/fluent-context.json artifacts/fluent/receipt.bin
cargo run --release --locked -- verify-fluent fixtures/fluent-keccak.wat main 100000 fixtures/fluent-context.json artifacts/fluent/receipt.bin
```

The fixture hashes `abc`, writes its 32-byte digest and exits successfully. `--limits limits.json` may immediately follow either command. The JSON context is a verifier-selected invocation input; it is never adopted from the receipt.

```sh
cargo test --release --locked --test fluent --test fluent_cli
make build
make clippy
make test
make fmt
```

The tests compare outcomes and complete diagnostic memory against independent canonical execution with a port of the frozen host handlers. They cover fuel/OOG, full-width manual charges, signed exits, I/O error precedence, append/forward behavior, service rejection, Keccak rate boundaries and aliases, unaligned permutation, tail calls, real proofs and altered statements/claims. These checks are not a full Fluentbase conformance suite or a soundness audit. `exec`/`resume`, storage/state authentication, nested calls and rollback remain separate tasks.
