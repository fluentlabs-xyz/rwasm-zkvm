# Documentation

Start with the [repository quick start](../README.md#quick-start), then choose the
interface or implementation detail you need.

## Guides

- [CLI](guides/cli.md): proof generation, independent verification and syscall frames.
- [Rust API](guides/rust-api.md): compile, prove, serialize and verify in a host application.
- [Development](guides/development.md): workspace ownership, validation and CI proof shards.
- [Application examples](../examples/apps/README.md): chess and hash proof suites.
- [Recursive STF kernel](guides/stf.md): shared storage, native frames and recursive app-proof verification.
- [Unified native block execution](guides/unified-blocks.md): app switches inside one capacity-segmented proof execution.
- [Authenticated continuations](guides/continuations.md): interruption proofs and root-only resume handles.
- [Stateless nested calls](guides/stateless-exec.md): `_exec`, A → B → C and real proof bundles.
- [Hello world](../examples/hello-world/README.md): stateless guest build and proof.

## Architecture

- [Pipeline and crate boundaries](architecture/overview.md).
- [General lowering](architecture/lowering.md): control flow, stacks, calls and invocation memory.
- [Integer lowering](architecture/integers.md): i32, i64 snippets and widened arithmetic.
- [Memory and tables](architecture/memory.md): mutable store, bounds and proved traps.

## Reference and security

- [Opcode coverage](reference/opcodes.md).
- [Resource limits](reference/limits.md).
- [Application syscalls](reference/syscalls.md).
- [Proof statement and trust boundaries](security/soundness.md).
- [Security and compatibility policy](../SECURITY.md).

## Performance

- [Benchmark setup and methodology](../benchmarks/README.md).
- [Unified native block measurements](benchmarks/2026-12-10-unified-blocks.md).
- [Native aggregation versus SP1 RV32 transaction emulation](benchmarks/2026-12-10-stf-emulation.md).
- [General-path measurements](benchmarks/2026-12-08-general-path-macos-arm64.md).
- [Native SP1 RV32 chess comparison](benchmarks/2026-12-09-native-sp1-chess.md).
- [Current SP1 interpreter comparison](benchmarks/2026-12-09-openvm-sp1-cpu.md).
- [Historical SP1 interpreter comparison](benchmarks/2026-12-04-openvm-sp1-cpu.md).
- [Native rWasm SP1 fork assessment](benchmarks/2026-12-04-sp1-native.md).
- [Measurement archive](benchmarks/README.md).

See [compiler optimizations and optional fuel](architecture/optimizations.md) for trusted-program profiles and current [lowering ablations](benchmarks/2026-12-09-lowering-optimizations.md).

[Control-flow register IR results](benchmarks/2026-12-09-register-ir.md) record the
opt-in allocator comparison and its current performance limits.

[32-bit Fibonacci measurements](benchmarks/2026-12-09-fib32.md) isolate a small
integer loop across register IR, native OpenVM and powdr-wasm.
