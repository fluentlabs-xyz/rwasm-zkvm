# CLI guide

From the workspace root, `cargo run --release --locked -- COMMAND ...` runs the
CLI. `make install` installs the same executable as `rwasm-openvm`.

```text
rwasm-openvm demo [output-directory]
rwasm-openvm prove [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <receipt.bin> [u32-inputs...]
rwasm-openvm verify [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <receipt.bin> [u32-inputs...]
rwasm-openvm prove-fluent [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <context.json> <receipt.bin> [u32-inputs...]
rwasm-openvm verify-fluent [--limits limits.json] <wasm-or-wat> <entrypoint> <fuel> <context.json> <receipt.bin> [u32-inputs...]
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
Changed code, inputs, fuel, resource policy or output claims invalidate a receipt.

`--limits` must immediately follow the command. See the [resource policy](../reference/limits.md)
for defaults and supported bounds.

The framed commands accept JSON containing `input`, `return_data`, `state` and
`max_output_bytes`. Their allowed imports and input framing are described in the
[syscall reference](../reference/syscalls.md). Use the
[application Makefiles](../../examples/apps/README.md) for complete guest build,
context construction, proof and fresh-process verification examples.
