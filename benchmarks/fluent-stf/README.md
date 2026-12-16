# Full Fluent block STF

Runs the production core STF on the same offline blocks as the native/SP1 fixture suite. The root executes transaction recovery, REVM, receipts, gas accounting and trie updates. Application frames execute as native lowered OpenVM instructions. `_exec` suspends an application and returns its request to the root; root-only `_resume` continues its preserved memory and registers. Root and applications share one OpenVM executable and continuation chain.

The EVM storage and nested fixtures retain the historical genesis EVM runtime. Its Wasm executes natively here, while it continues interpreting EVM bytecode. The rwasm-storage fixture is a direct rWasm contract. This removes rWasm interpretation from application execution; it does not compile EVM bytecode into native code.

This is separate from the small storage-kernel benchmarks. It does not add an OpenVM backend to the production STF repository.

## Setup and commands

Required sibling checkout: `../fluent-stf-sp1` at `4eec479539746f26bf540f6a3a5024e3db48a63b`. This local fixture-suite commit must be available; the runner never substitutes different fixtures. Rust 1.96.0 (the integrated Fluentbase revision requires at least 1.95), the pinned OpenVM `nightly-2026-02-28` guest toolchain, build-std sources and the production STF's cached mainnet/testnet genesis files are required. Cargo offline mode also requires the locked dependencies to be cached.

`run.py` prepares an ignored Fluentbase source checkout at PR #584 commit `cfea1af463bb9047fb0058295c514384b284da8c`. It verifies both source revisions before building. Keep that checkout clean. The root workspace, standalone host and RV32 guest have separate committed lockfiles. OpenVM stays pinned to `05f3b73e7294fbb6d38155abafc98f1fe2bcfb73`.

From the repository root:

```sh
python3 benchmarks/fluent-stf/run.py --samples 3 --threads 8 --output artifacts/fluent-stf/cpu
python3 benchmarks/fluent-stf/run-proofs.py --samples 3 --threads 8 --output artifacts/fluent-stf/proofs
RUSTC_WRAPPER= cargo +stable test --release --locked -p rwasm-stf --test native_runtime
RUSTC_WRAPPER= CARGO_TARGET_DIR="$PWD/target" cargo +stable test --release --locked --manifest-path benchmarks/fluent-stf/host/Cargo.toml --lib
```

After generating a rwasm-storage proof, run the real-receipt adversarial test:

```sh
FLUENT_STF_PROOF_DIR="$PWD/artifacts/fluent-stf/proofs/rwasm-storage-proof" RUSTC_WRAPPER= CARGO_TARGET_DIR="$PWD/target" cargo +stable test --release --locked --offline --manifest-path benchmarks/fluent-stf/host/Cargo.toml --test proof_rejections -- --ignored
```

Output directories must be new. The proof runner executes all nine fixtures three times, then proves empty, transfer-10, nested-abc and rwasm-storage once each, with independent verification processes. `--proof-cases` selects a different set, including transfer-1/100 and the EVM storage cases if desired. `--phase execute` and `--phase prove` allow the two stages in one output directory. Execution samples generate no proofs. Proving is CPU only, with eight Rayon threads by default.

For an already built guest:

```sh
RAYON_NUM_THREADS=8 target/release/prove-native-stf prove ../fluent-stf-sp1/fixtures/stf/nested-abc artifacts/fluent-stf/nested
RAYON_NUM_THREADS=8 target/release/prove-native-stf verify ../fluent-stf-sp1/fixtures/stf/nested-abc artifacts/fluent-stf/nested
```

## Integration and verification

`crates/stf/src/runtime.rs` implements PR #584's `RuntimeExecutor` using native frames. The fixture STF still uses REVM v107 and the older Fluentbase facade; `runtime/` adapts its existing entry points to the new executor interface. It preserves the canonical interpreter outside the explicitly selected native scope. The proof guest selects `native-exec` and has no interpreter fallback. This does not migrate production REVM to v120 or replace its resolver with `JournalCodePreimages`.

The host first executes the STF to discover a transcript. That transcript and module preimages are untrusted witness data. Verification does not replay the STF or the apps. It reconstructs the linked executable from the approved root ELF and admitted code, checks the consuming continuation ledger and derives the expected executable commitment. The proof constrains every real root request field and payload byte, native interruption's hash/input/state/fuel, live-memory read, result, fuel accounting and resume. Missing, changed, additional or reordered operations cannot be accepted by supplying a different transcript alone.

The public statement is SHA-256 of the existing 128-byte core-STF public prefix. The fixture's expected header/state/receipts/gas and prefix are also checked in host discovery. This scope excludes DA/KZG verification and Nitro attestation, matching the offline SP1 core-STF suite.

The root ELF reserves 192 MiB of application arena and 256 bytes of bridge state in BSS, before the root allocator's `_end`. Compiler-derived bounds isolate application memories and private frame data. The loader omits implicit BSS zeroes; file-backed ELF bytes and the heap boundary are preserved. Supported deterministic initializers may be evaluated during authenticated executable construction; insufficient fuel retains the original proved initialization path. This specialization is confined to the admitted-module profile.

Keccak in the Rust root and admitted frames’ `_keccak256`/`_keccak256_permute` imports uses the pinned OpenVM Keccak circuit. Software hashing compiled into the historical genesis runtime’s Wasm is preserved. `crypto/` contains two small upstream RustCrypto permutation crates because dependencies use both SHA3 API generations. Only the proof-target full 24-round permutation dispatch changes; digest encoding, padding and streaming remain upstream. See [the patch record](crypto/NOTICE.md). Default RV32 roots now use the pinned OpenVM ECC-accelerated k256 fork with a small `FieldElement` compatibility facade for `sp1-curves`. Field-only controls retain RustCrypto recovery with accelerated coordinate-field multiplication; the default Wasm root now has a full-ECC backend. See [the signature modes](#accelerated-signatures-and-matched-field-controls); earlier reports retain their original software-recovery measurements.

## Bounds and unsupported cases

The benchmark profile supports these nine fixtures; it is not complete production network support. Application code must already have chain admission. Hash and bytecode decoding do not establish Wasm validation by themselves. Privileged system Wasm hints must come from the approved chain runtime policy.

Discovery is bounded to 64 MiB, 4,096 bridge operations and 64 modules. Each preimage is bounded by the chain's 12 MiB limit, bridge I/O by 2 MiB, native program length by 2^22 instructions, and live application placement by the reserved arena. Decode limits apply before vector allocation. Ordinary contract traps/refunds, privileged deployment and engine-metered precompiles are rejected by the full-proof linker. Normal system-runtime reverts and the nested fixture's rollback are supported. The CPU adapter supports additional trap outcomes, which must not be confused with full-proof coverage.

Current full-STF profiles use the pinned SDK's 100-bit application parameter profile, maximum trace height 24, sparse initial memory, native Keccak and compressed recursive proofs. Earlier RV32 measurements used height 22 as recorded in their reports. Proving timings exclude discovery, ELF/link preparation, key generation and independent verification; all those measurements are recorded separately. Existing SP1 measurements use their own circuit/parameter profile. Comparisons are end-to-end implementation measurements, not isolated measurements of context-switch cost or matched security parameters.

## Full-block four-backend comparison

`fixtures/evm-block` is the deterministic synthetic EVM Block, not a recorded network block. Its eight signed transactions include four transfers, A → B → C delegate calls with C rollback, EVM storage commit and revert, and a direct rWasm storage interruption. The reference generator computes the real transaction/receipt/state tries and checks balances, nonce, gas, receipt statuses and storage independently. No golden result is supplied to a proof guest.

The comparison labels mean:

| Label | Proved root and application execution |
|---|---|
| rWasm OpenVM General | Full production STF compiled through Wasm/rWasm; canonical rWasm application interpreter inside |
| rWasm OpenVM Interruptions | RV32 production STF root; admitted rWasm application frames lowered natively, `_exec` interruptions and root-only `_resume` |
| RISC-V SP1 General | Full production STF compiled to SP1 RV64; canonical rWasm application interpreter inside |
| RISC-V OpenVM General | Full production STF compiled to OpenVM RV32; canonical rWasm application interpreter inside |

All rows use identical serialized input blocks and check the same production 128-byte core-STF prefix. OpenVM exposes its SHA-256 digest; the rWasm General output ABI additionally commits that digest with Keccak. SP1 exposes the prefix itself. These are distinct proof configurations, with no assertion of matched security or crypto acceleration. Historical EVM bytecode is still interpreted in all rows.

Build the general guests and standalone hosts before measuring:

```sh
make -C benchmarks/fluent-stf build-general
# Also run make -C benchmarks/fluent-stf build for the Interruptions row.
python3 benchmarks/fluent-stf/run-matrix.py --backends rv32 rwasm --cases evm-block --threads 8 --output artifacts/fluent-stf/general-matrix
```

For SP1, pass `--sp1-binary /absolute/path/to/stf-sp1-bench --sp1-elf /absolute/path/to/stf.elf`. Use the CPU CLI and locked RV64 ELF from the pinned sibling fixture suite. Each selected cell executes once, creates a compressed proof and verifies it in a fresh process. Runs are sequential; binaries, source hashes and separate setup/proving/verification metrics are retained. Run without other builds or proofs. `--resume` skips only completed verified cells after checking all source and binary fingerprints; it refuses incomplete cells for inspection.

`prepare-general.py` prepares an isolated source clone at the same Fluentbase revision and disables only wall-clock Prometheus metrics for proof targets. It never edits the primary clone or a developer checkout. Both General guests retain the canonical interpreter. Both Rust root compilation paths use the constrained Keccak permutation (native guest instruction on RV32, existing syscall import on Wasm); other crypto acceleration can still differ by backend. A small aHash patch selects fixed non-cryptographic cache seeds on proof targets; other Wasm entropy requests fail explicitly. Floating-point support is not enabled. The Wasm build uses Rust 1.96.0, fat LTO and Binaryen 116 `-Oz --gufa-optimizing`; build metadata records the actual versions and binary hashes.

The General Wasm profile explicitly selects 128 MiB source, 4,194,304 canonical instructions, 256 MiB linear memory and 16,777,216 emitted native instructions. Shared defaults stay 16 MiB, 65,536 instructions and 64 MiB respectively. All layout, opcode and native-program checks remain enforced, and verifier reconstruction selects the same policy. The full Wasm guest requires the height-24 OpenVM parameter profile; all current RV32 profiles also select height 24 for the matched signature matrix. Historical RV32 measurements used height 22.

Regenerate the mixed fixture into a new directory and compare before replacing anything:

```sh
target/release/generate-fluent-block --evm /tmp/evm-block-regenerated
RUSTC_WRAPPER= CARGO_TARGET_DIR="$PWD/target" cargo +1.96.0 test --release --locked --offline --manifest-path benchmarks/fluent-stf/host/Cargo.toml --test fluent_block
```

## Optimized interruption bridge

The root/native ABI uses fixed RV32 words and borrowed request slices. Every scalar,
including unused fields, and every payload byte is checked against the verifier-reconstructed
invocation. Replies point into committed metadata outside application memory; execution
results are checked against the live native frame before those bytes are returned. Postcard
is retained only for the untrusted host discovery file, outside proved execution.

The root authenticates a module on first use and retains its code-hash handle across
transaction resets, matching canonical module-cache residency. This avoids repeated
serialization and hashing without accepting a new unauthenticated module. Word copies
and comparisons preserve a byte fallback for unaligned pointers and exact trailing bytes.
Dispatch uses bounds-checked jump tables. Root calls preserve the RV32 ABI register set;
application interruptions preserve all live registers, PC and private memory.

To attribute execution instructions, without generating a proof:

```sh
RAYON_NUM_THREADS=8 target/release/prove-native-stf profile benchmarks/fluent-stf/fixtures/evm-block artifacts/fluent-stf/profile
```

The profile sums per-PC frequencies across every continuation segment and reports root,
application and bridge instructions, ELF function counts and per-segment AIR heights.
These are execution counts, not a division of proving time.

Rerun the matched five-fixture CPU proof comparison in a new directory:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends interruptions rv32 --threads 8 --output artifacts/fluent-stf/optimized-matrix
```

## Raw bytecode witnesses

The pinned STF supports legacy fixed-int bincode and a versioned raw-bytecode witness. Both
represent the same blocks and core-STF statement. The raw path retains immutable bytecodes,
checks their hash and bounded rWasm encoding once, and passes Fluentbase `VerifiedCode` handles
through the scoped executor. Existing `execute`/`warmup` implementations remain valid through
default forwarding methods. Legacy witnesses retain their original decoding and execution path.
Module admission, live journal routing, privileges, gas, rollback and root-only resume are unchanged.

Select the new transport explicitly after rebuilding the selected guests:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends interruptions rv32 --witness-format raw --threads 8 --output artifacts/fluent-stf/raw-matrix
```

The converter creates ignored raw fixtures and checks decoded-input equality. The runner compares
all golden block fields against the original fixture and records its legacy input checksum.
All selected backends consume identical raw bytes; comparisons with older reports use the same
blocks with different witness transport. `--witness-format legacy` remains the default. The SP1 guest uses `execute_witness` to retain the verified-code catalogue throughout execution.
The Fluentbase/STF pins are local commits until published; local source repositories or Cargo's
seeded Git cache must contain them.

## EVM Block and Fluent Block

`fixtures/evm-block` is the earlier mixed fixture, renamed without changing its input bytes,
post-state or block hash. Its eight transactions comprise four value transfers, nested EVM
rollback, EVM storage commit/revert and one direct rWasm storage call. Historical raw reports
using fixture ID `fluent-block` refer to this EVM-heavy block.

`fixtures/fluent-block` is a different block: eight signed calls to eight direct rWasm contracts,
with no EVM owner runtime or EVM bytecode in its code witnesses. Each contract writes 42 through
49 to its own slot zero, starting from 7. All eight receipts succeed, with eight interruptions
and eight root resumptions. The block uses 208,424 gas. Both fixtures are synthetic full core-STF
blocks with transaction recovery, REVM routing, receipts and trie updates inside the proof.

Generate either fixture into a new directory:

```sh
target/release/generate-fluent-block /tmp/fluent-block-new
target/release/generate-fluent-block --evm /tmp/evm-block-new
```

Raw fixture cache paths include the legacy input checksum so older artifacts are retained and
cannot be mistaken for the new block. The comparison must rebuild all selected guests with raw
witness support before measuring; SP1 retains its existing crypto/circuit configuration.

To prove the new Fluent Block with all four profiles, build the OpenVM guests/hosts and the
pinned sibling SP1 fixture guest and CPU host, then run:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends interruptions rv32 sp1 rwasm --cases fluent-block --witness-format raw --threads 8 --sp1-binary /absolute/path/to/stf-sp1-bench --sp1-elf /absolute/path/to/stf.elf --output artifacts/fluent-stf/direct-rwasm-block
```

The native linker derives compact linear-memory reservations from authenticated initializer
instructions when growth is constant, cannot repeat and cannot be reentered by the body.
Dynamic growth or unknown control flow keeps the full reservation. Logical memory limits,
fuel, bounds checks and verifier reconstruction remain the same. This fits eight independent
one-page contracts in the existing 192 MiB application arena without sharing their storage.

[Matched four-profile Fluent Block results and proof evidence](../../docs/benchmarks/2026-12-15-direct-rwasm-block.md).

## Accelerated signatures and matched field controls

All current OpenVM full-STF profiles select trace height 24 and the same secp256k1 coordinate,
scalar and ECC configuration. `interruptions`, `rv32` and `rwasm` use the pinned OpenVM k256
recovery/point algorithms. The Wasm guest has an explicit instruction bridge; the root and
application interpreter remain Wasm. `interruptions-field`, `rv32-field` and `rwasm-field`
retain RustCrypto recovery with accelerated coordinate-field multiplication only.

Every row proves the same raw-v1 Fluent Block, includes sender recovery and state/trie work,
and retains contract fuel/gas accounting. General profiles interpret applications. The
interruption profiles execute native rWasm frames in the same root proof. Proof-system
segmentation is distinct from application interruptions and is available in both SDKs.
SP1 retains its pinned RV64 guest and crypto patches. CPU, requested Rayon threads, input,
public core-STF result, proof compression and timing boundaries are aligned; proof protocols,
compiler targets, wrapper ABIs and security profiles differ.

Build both controls after the regular guests/host:

```sh
make -C benchmarks/fluent-stf build build-general
make -C benchmarks/fluent-stf signature-tests
python3 benchmarks/fluent-stf/run-matrix.py --backends interruptions rv32 rwasm sp1 interruptions-field rv32-field rwasm-field --cases fluent-block --witness-format raw --threads 8 --sp1-binary /absolute/path/to/stf-sp1-bench --sp1-elf /absolute/path/to/stf.elf --output artifacts/fluent-stf/wasm-full-ecc
```

The field controls have separate manifests, lockfiles and guest artifacts. `crypto/NOTICE.md`
records the exact guest-only patches. The native modular API constrains results to canonical
residues before exposing bytes. The explicit Wasm modular import is separate from the chain
ABI and ordinary compiler constructors reject it. Full-ECC compilation requires the matching
executable/circuit profile. Existing constructors and the canonical syscall ABI remain valid.
See [native crypto configuration](../../docs/guides/native-crypto.md).

Tests compare against software recovery, prove the Wasm implementation with independent
verification, reject unreduced congruent results, and preserve bounds/aliasing and the chain
curve ABI's degenerate-input behavior. The [earlier six-mode measurement](../../docs/benchmarks/2026-12-16-fluent-stf-signature-acceleration.md)
predates full-ECC Wasm and records its previous field-only result.

[Seven-mode full-ECC Wasm proof measurements](../../docs/benchmarks/2026-12-16-fluent-stf-wasm-ecc.md).

The [square-root and marshalling rerun](../../docs/benchmarks/2026-12-16-fluent-stf-sqrt-marshalling.md)
uses constrained square-root hints and aligned crypto word copies. To compare only these
two modes on a quiet machine after building the host and full-ECC Wasm root:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends rv32 rwasm --cases fluent-block --witness-format raw --threads 8 --output artifacts/fluent-stf/sqrt-marshalling-rerun
```

The [compiler compaction and trace-reduction comparison](../../docs/benchmarks/2026-12-16-fluent-stf-compiler-compaction.md)
keeps both guest binaries unchanged and rebuilds only the General host/compiler. It measures
the same two profiles and block using the command above with a new output directory.
Compilation-only inspection is available via `prove-general-stf rwasm inspect FIXTURE OUTPUT`;
inspection does not execute or prove the block. See [compiler invariants](../../docs/architecture/compiler-compaction.md).

## Experimental fixed-code STF circuits

`rwasm-specialized` preprocesses the expected native STF instruction image into fixed
region AIRs. This changes app/verifier identity. General modes retain their program ROM.
See [circuit invariants and setup](../../docs/architecture/fixed-stf-circuits.md) and
[measured results](../../docs/benchmarks/2026-12-16-fluent-stf-fixed-circuits.md). Key generation is reported separately
because fixed-code preprocessing moves work into setup. After building the host:

```sh
python3 benchmarks/fluent-stf/run-matrix.py --backends rv32 rwasm rwasm-specialized --cases fluent-block --witness-format raw --threads 8 --output artifacts/fluent-stf/fixed-code-rerun
```
