# Capacity and resource profiles

The default profile admits a 16 MiB module, 65,536 canonical instructions and 1,024 pages (64 MiB) of guest linear memory. General execution defaults to a budget of 67,108,864 canonical instructions. Native expansion defaults to 1,048,576 OpenVM instructions, which fits the production App parameters at trace height 2^20. The first exhausted budget returns an error; a maximum-sized source file is not a guarantee that its computation fits every other budget.

| Field | Default | Upper bound | Unit |
|---|---:|---:|---|
| `max_wasm_bytes` | 16,777,216 | 134,217,728 | Input binary bytes, including custom sections |
| `max_compiled_instructions` | 65,536 | 4,194,304 | Whole canonical module, including initializer/snippets |
| `max_memory_pages` | 1,024 | 4,096 | 64 KiB pages; zero is allowed |
| `max_execution_steps` | 67,108,864 | 2,147,483,647 | Canonical instructions executed on the general path |
| `max_native_instructions` | 1,048,576 | 16,777,216 | Emitted native instructions |

The larger selectable ceilings admit the full core-STF Wasm benchmark; defaults remain unchanged. Admission is also bounded by emitted native code and the checked 512 MiB layout.

All caps except memory pages must be positive. Larger values are rejected by this capacity envelope. The pure i32 invocation ABI, canonical value-stack/headroom and 1,024-call recursion limits remain unchanged. The separate [Fluentbase profile](syscalls.md) adds bounded byte I/O and selected imports; FPU remains outside scope.

The execution budget is a service bound on prover work, not a canonical limit. Fuel does not bound the instruction count tightly: the canonical i64 division and remainder snippets loop for thousands of instructions on a constant charge, so an execution of a few thousand fuel can run more than a million instructions, and a fuzz case with 200,000 fuel ran past the default budget of 67 million. A caller that must prove every execution within a fuel limit has to size the budget for that worst case, about 840 instructions per unit of fuel.

The committed program is one trace, so `max_native_instructions` fixes the minimum trace height of the proof system. A budget above the default selects the taller App parameter profile, up to the 2^24 those parameters support, and with it a different verifying key. Prover and verifier construct it from the policy with `CpuProver::with_limits` or `FluentProver::with_limits`; the CLI does so for `--limits`.

## Select a policy

Library callers use `RwasmProgram::compile_with_limits(wasm, entrypoint, ResourceLimits { ... })`. `RwasmProgram::compile` uses defaults. The public `limits()` method reports the selected policy.

The CLI accepts `--limits limits.json` immediately after `prove` or `verify`. The example below is checked in as [`fixtures/limits-small.json`](../../fixtures/limits-small.json). Missing JSON fields use defaults; unknown fields and profiles outside the supported envelope fail explicitly.

```json
{
  "max_wasm_bytes": 1048576,
  "max_compiled_instructions": 8192,
  "max_memory_pages": 16,
  "max_execution_steps": 65536,
  "max_native_instructions": 262144
}
```

```sh
mkdir -p artifacts/capacity
cargo run --release --locked -- prove --limits fixtures/limits-small.json fixtures/add.wat main 1000 artifacts/capacity/add.bin 17 25
cargo run --release --locked -- verify --limits fixtures/limits-small.json fixtures/add.wat main 1000 artifacts/capacity/add.bin 17 25
```

The verifier selects the policy; it never adopts one from an untrusted receipt. Both sides must use the same values even if a differing cap would not affect this particular result. All five limits enter the code identity and invocation metadata. Canonical reference compilation and its store use the same memory cap. Code identity is `code/v4`; native statements use `v5` or `general/v3`. Receipts from earlier identity/statement versions must be regenerated.

## Layout and native code

The checked allocator reserves the entire guest-memory capacity before stacks, globals, tables, PC map, data, expanded elements and segment flags. Every section is sized from the canonical artifact and allocated without overlap inside OpenVM's 512 MiB main address space. Four-byte alignment and address overflow are checked. The original one-MiB-separated blob windows no longer exist.

Constants are encoded with the existing ALU-immediate and LUI chips. The ALU immediate format permits a low 16-bit word and a third byte of 0 or 255, rather than arbitrary 24-bit values. Other constants use LUI plus a low-bit OR. Real proof tests cover these encoding boundaries.

Native branches can span the generated program rather than stopping at one MiB. Their offsets must fit both the native PC range and an unambiguous signed field representation. A proof test executes both a forward call and a backward tail jump across an unused function whose lowering spans more than one MiB.

## Validate

```sh
make capacity
make build
make clippy
make test
make fmt
make e2e-full
```

Capacity tests cover an exact 16 MiB binary and a valid binary one byte larger, a verified proof at exactly 65,536 opcodes and rejection beyond that count, exact/native-budget overflow, access at the final word of a 64 MiB memory, growth to that size, atomic out-of-bounds stores, unsigned overflow operands, and runtime-store isolation. Other cases prove a large passive data blob with a decoded element blob larger than one MiB, zero-page profiles, policy binding and separate-process CLI verification.

Reports and serialized receipts are written to ignored `artifacts/capacity/`. These are single CPU correctness samples. The 16 MiB file test uses a custom section; the 64 MiB tests touch sparse memory. They do not establish throughput for 16 MiB of executable code, a fully populated 64 MiB memory or bulk copying that entire memory. Data-heavy initialization and long execution can cost much more proving time and RAM; CPU/GPU capacity benchmarks remain separate work.

A [recorded capacity validation](../benchmarks/2026-12-07-capacity-macos-arm64.json) includes the source fingerprint, proof metrics and receipt hashes for eight representative samples. Timings were collected alongside other regression proofs and are not isolated performance measurements.
