# Capacity and resource profiles

The default profile raises module input from 1 MiB to 16 MiB, compiled code from 4,096 to 65,536 canonical instructions and guest linear memory from four pages to 1,024 pages (64 MiB). General execution permits 1,048,576 canonical blocks. Native expansion is separately limited to 1,048,576 OpenVM instructions, keeping the fixed production App parameters at log height 20. The first exhausted budget returns an error; a maximum-sized source file is not a guarantee that its computation fits every other budget.

| Field | Default and supported upper bound | Unit |
|---|---:|---|
| `max_wasm_bytes` | 16,777,216 | Input binary bytes, including custom sections |
| `max_compiled_instructions` | 65,536 | Whole canonical module, including initializer/snippets |
| `max_memory_pages` | 1,024 | 64 KiB pages; zero is allowed |
| `max_execution_steps` | 1,048,576 | Canonical block visits in general execution |
| `max_native_instructions` | 1,048,576 | Emitted native instructions |

All caps except memory pages must be positive. Larger values are rejected by this capacity envelope. The pure i32 invocation ABI, canonical value-stack/headroom and 1,024-call recursion limits remain unchanged. The separate [Fluentbase profile](fluentbase-imports.md) adds bounded byte I/O and selected imports; FPU remains outside scope.

## Select a smaller policy

Library callers use `RwasmProgram::compile_with_limits(wasm, entrypoint, ResourceLimits { ... })`. `RwasmProgram::compile` uses defaults. The public `limits()` method reports the selected policy.

The CLI accepts `--limits limits.json` immediately after `prove` or `verify`. The example below is checked in as [`fixtures/limits-small.json`](../fixtures/limits-small.json). Missing JSON fields use defaults; unknown fields and profiles outside the supported envelope fail explicitly.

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

The verifier selects the policy; it never adopts one from an untrusted receipt. Both sides must use the same values even if a differing cap would not affect this particular result. All five limits enter the code identity and invocation metadata. Canonical reference compilation and its store use the same memory cap. Code identity is `code/v2`; native statements use `v4` or `general/v2`. Earlier receipts must be regenerated.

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

A [recorded capacity validation](benchmarks/2026-12-07-capacity-macos-arm64.json) includes the source fingerprint, proof metrics and receipt hashes for eight representative samples. Timings were collected alongside other regression proofs and are not isolated performance measurements.
