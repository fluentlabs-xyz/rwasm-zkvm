# CLI guide

From the workspace root, `cargo run --release --locked -- COMMAND ...` runs the
CLI. `make install` installs the same executable as `rwasm-openvm`.

```text
rwasm-openvm demo [output-directory]
rwasm-openvm prove [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <receipt.bin> [u32-inputs...]
rwasm-openvm verify [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <receipt.bin> [u32-inputs...]
rwasm-openvm prove-fluent [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <context.json> <receipt.bin> [u32-inputs...]
rwasm-openvm verify-fluent [--no-fuel] [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <context.json> <receipt.bin> [u32-inputs...]
```

Create the receipt's parent directory before proving. Inputs are unsigned i32 bit
patterns: use `4294967295` for `-1`. Commands emit JSON and return a nonzero status
on failure. The demo includes canonical execution and a serialized receipt roundtrip.

```sh
mkdir -p artifacts
cargo run --release --locked -- prove fixtures/add.wat main 1000 artifacts/add.bin 17 25
cargo run --release --locked -- verify fixtures/add.wat main 1000 artifacts/add.bin 17 25
```

Verification takes the expected invocation again. It reconstructs the executable,
initial memory and verifier configuration; it does not trust a receipt-provided key.
Changed code, inputs, metered fuel, resource/compiler policy or output claims invalidate a receipt.

Flags must precede positional arguments. Use `--no-fuel` for trusted programs on
both proving and verification:

```sh
cargo run --release --locked -- prove --no-fuel fixtures/add.wat main 0 artifacts/add-unmetered.bin 17 25
cargo run --release --locked -- verify --no-fuel fixtures/add.wat main 0 artifacts/add-unmetered.bin 17 25
```

Fuel stays enabled by default. With `--no-fuel`, the positional fuel argument is
ignored, fuel outcome fields are zero, and fuel-query/manual-charge imports are
rejected. Memory checks and the separate execution budget remain enforced. See
[compiler options and optimizations](../architecture/optimizations.md).
For reproducible ablations, `--compiler-options options.json` selects the complete
verifier policy; unknown fields are rejected.

`--limits` accepts a separate resource-policy file. See the [resource policy](../reference/limits.md)
for defaults and supported bounds.

The framed commands accept JSON containing `input`, `return_data`, `state` and
`max_output_bytes`. Their allowed imports and input framing are described in the
[syscall reference](../reference/syscalls.md). Use the
[application Makefiles](../../examples/apps/README.md) for complete guest build,
context construction, proof and fresh-process verification examples.

Control-flow register allocation is opt-in. To enable it,
use `--compiler-options options.json` containing `{"register_ir": true}` on both
prove and verify. See [compiler optimization policies](../architecture/optimizations.md).
