# Fluent Block: full ECC in the Wasm General root

The full Wasm/rWasm STF now uses OpenVM secp256k1 point and coordinate/scalar arithmetic
circuits. Its root remains Wasm and its applications remain interpreted. This accelerates
cryptography independently of application `_exec` interruptions or root-only `_resume`.
The RV32 full-ECC guests and three field-only controls are measured alongside it.

## Seven fresh, independently verified proofs

Measured December 16, 2026 on Apple M5 Max, 48 GiB RAM, 18 logical CPUs. Every row uses
**eight Rayon workers**, CPU only, one prover at a time, and one sample. All seven create
real compressed proofs and pass verification in separate fresh processes. No validation
builds or other proof tests ran concurrently with the timed matrix.

| Execution mode | Signature acceleration | Proving | Executed instructions | Segments | Fresh verification | Proof bytes |
|---|---|---:|---:|---:|---:|---:|
| rWasm OpenVM General | Full ECC | 256.25 s | 31,511,691 | 4 | 9.47 ms | 267,383 |
| rWasm OpenVM Interruptions | Full ECC | 33.79 s | 1,908,050 | 1 | 9.50 ms | 267,287 |
| RISC-V SP1 General | Pinned SP1 crypto | 428.10 s | 5,235,185 | — | 25.34 ms | 1,272,697 |
| RISC-V OpenVM General | Full ECC | 36.91 s | 2,271,133 | 1 | 9.57 ms | 267,287 |
| rWasm OpenVM General | Field only | 3,968.93 s | 535,752,097 | 69 | 10.06 ms | 315,431 |
| rWasm OpenVM Interruptions | Field only | 591.17 s | 76,580,001 | 10 | 9.46 ms | 267,287 |
| RISC-V OpenVM General | Field only | 619.27 s | 76,943,470 | 10 | 9.46 ms | 267,287 |

Full-ECC Wasm takes **256.25 s**, against **3,968.93 s** for its field-only control:
**15.49× faster**. Executed instructions fall **94.12%**, with 69 → 4 segments. Instruction
counts are architecture-specific and do not divide proving time into component costs.

Full-ECC Wasm is **1.67× faster than SP1** in this run. Full-ECC interruptions are
**12.67× faster than SP1**, and RV32 General is **11.60× faster**. The General result
separates crypto/backend gains from application interruptions. Wasm General still takes
**6.94×** the proving time of RV32 General. The eight contracts are tiny, and single samples
do not establish small performance differences or throughput for larger applications.

## Identical block and operational settings

The same synthetic **Fluent Block** has eight signed direct rWasm storage calls. Distinct
contracts write 42 through 49 to their own slot zero, initially 7. All receipts succeed,
using **208,424 gas**. There are eight native entries, eight `_exec` interruptions, eight
root resumptions and 44 bridge operations in the interruption modes. General modes interpret
those same applications. Sender recovery, REVM routing, receipts and state/trie processing
remain inside every proof. DA/KZG, Nitro attestation and settlement are outside this scope.

All rows consume byte-identical raw-v1 witnesses and validate the same 128-byte core-STF
public prefix. OpenVM commits its SHA-256 digest; the Wasm frame ABI additionally commits
that digest with Keccak. SP1 exposes the prefix. This is the direct-rWasm fixture introduced
on December 15, not the earlier mixed EVM Block or a recorded network block.

Timing covers each SDK's compressed proving call, including its proof-system recursion.
Builds, discovery, executable preparation, key generation and verification are excluded
consistently and retained as separate metrics. All host binaries are arm64. Rayon/Tokio
threads are eight; SP1 core, recursion-prover, recursion-executor and splicing worker counts
are each one, as in the previous run. Every OpenVM mode uses the same height-24
`app_params_with_100_bits_security` configuration with p/n modular, secp256k1 ECC and Keccak
circuits. Outer fuel is disabled; application gas/fuel accounting remains enforced.

Full-ECC modes reuse the same pinned OpenVM recovery and point/windowing algorithms. Wasm
square roots use deterministic constrained modular exponentiation/Tonelli-Shanks, while RV32
uses OpenVM's constrained hints. Wasm also retains its byte ABI, stack lowering, execution
budget and larger root program. The three field-only controls retain the original RustCrypto
recovery algorithm and accelerate coordinate multiplication only. SP1 retains its unchanged
RV64 ELF and patched crypto (SDK 6.3.1, internal crates 6.8.0, circuit v6.1.0).

Operational settings and the core-STF result are aligned; proof protocols, compiler targets,
wrapper ABIs and security profiles differ. This is not a matched-security comparison.
Both SDKs support proof segmentation/continuations, distinct from app interruptions.

## Implementation and compatibility

The explicit `compile_fluent_with_native_crypto` compiler profile admits the separate
`rwasm_openvm_crypto_v1.modular` ABI. It constrains Add/Sub/Mul/Div/Equal over p/n, including
canonical bytes, zero-division rejection, selectors, bounds and aliases. The matching
`executable_with_native_crypto` constructor emits modular and ECC instructions. Curve calls
preserve the chain ABI's degenerate zero-inverse and off-curve formula behavior, together
with its existing equal-point malformed-input halt. The private import is rejected by
ordinary and admitted-module constructors; existing constructors and chain syscall IDs
retain their behavior. The verifier derives the executable independently.

Only the full-ECC Wasm workspace patches the pinned OpenVM modular/curve macros to route
operations through its Wasm bridge. Host and RV32 dispatch are unchanged. The field-only
Wasm workspace is separately locked and shares the same STF entrypoint. This remains a
benchmark-local STF integration rather than a production STF backend change.
[API and ABI](../guides/native-crypto.md) · [Exact patches and licenses](../../benchmarks/fluent-stf/crypto/NOTICE.md).

## Validation and provenance

Workspace build/check, Clippy, formatting and test-group checks pass, as does standalone
host Clippy. Focused library, memory, mixed-crypto, fuzz-smoke, modular/ECC proof, host and
block-fixture regressions pass. EVM and Fluent Block fixtures regenerate byte for byte.

Both full-ECC implementations match and prove all **64 software-oracle recovery cases**,
including high-s, both parities, valid/invalid recovery IDs 2/3, bad lengths/scalars/IDs,
scalar-order boundary prehashes, and coordinate/scalar square-root edge cases. Fresh SDK
verifiers accept the proofs and reject altered public values. The native field control
executes all 64 cases and proves a representative 20-case subset. Wasm field-only executes
29 cases; its real full-block proof is measured above.

Core proofs cover p/n boundary arithmetic, aliased/unaligned buffers, wrong executable,
invalid selectors, zero division, memory bounds, off-curve and degenerate points. An
unreduced congruent scalar output is rejected. The new interruption receipt rejects all
**17 invocation/memory/replay/encoding mutations**; SP1 rejects changed public statements.
Full `make test` and remote CI were not run.

After the timed run, source fingerprints, all **ten current and archived asset hashes**,
and all **21 phase reports** were checked again. Code, receipts and phase logs remain under
ignored `artifacts/fluent-stf/2026-12-16-wasm-ecc/`. Python's platform string reports x86_64;
the measured native hosts were all verified arm64.

- Source: `da10f9d71db26717c732dd4255c895c6c99734c4` on `devel`.
- Fluentbase: `cfea1af463bb9047fb0058295c514384b284da8c`.
- Fluent STF: `4eec479539746f26bf540f6a3a5024e3db48a63b`.
- OpenVM: `05f3b73e7294fbb6d38155abafc98f1fe2bcfb73` (v2.1).
- rWasm: `70629413bb4c155945d1010194a24e42c78db7c4`.
- Raw witness SHA-256: `7288056bda7a62d5a1b0d1bceb227a87b48fc2d75dea7bf1d24f590b2cee7b62`.
- Block hash: `2175c9225c25aaf853920657780fb1c55da3d60a27dd24b00f5c3e41af8301dd`.
- Public prefix SHA-256: `3de9cdaaa077a14c2701b5e481ed5a4d1e11ee31a72e683b7a63aa9e9f529532`.
- Source fingerprint SHA-256: `d6bc875903d41a16b775ac1cc715056ee5a74d73697e311933f7197a31df01d1`.

[Raw measurements, source/asset hashes and integrity checks](2026-12-16-fluent-stf-wasm-ecc.json) ·
[Earlier field-only Wasm comparison](2026-12-16-fluent-stf-signature-acceleration.md) ·
[Build and reproduce](../../benchmarks/fluent-stf/README.md#accelerated-signatures-and-matched-field-controls).
