# Proved Fluentbase hello world

This is a real Rust/no-std Fluentbase SDK application, compiled to binary Wasm and
proved by the native rWasm/OpenVM backend. It uses `StatelessAPI` and
`stateless_entrypoint!` from [Fluentbase PR #583](https://github.com/fluentlabs-xyz/fluentbase/pull/583),
pinned to SDK commit `ed76f418dfe3dafc77403e3e7a7132627aac2ae7`. The SDK is not merged
into Fluentbase devel yet; the exact revision and guest lockfile make this reproducible.
The SDK addition preserves the syscall ABI; the zkVM retains its recorded host ABI pin.

```rust
pub fn hello_world(mut sdk: impl StatelessAPI) {
    sdk.write(b"Hello, World!");
}
stateless_entrypoint!(hello_world);
```

The input is empty raw bytes, without a blockchain-context header. No storage,
contract call, resumption or authenticated chain state is needed. The optimized
Wasm imports only `fluentbase_v1preview::_write`; the zkVM also constrains the output
digest and binds the exact program, invocation, fuel policy and returned bytes.

From the repository root:

```sh
rustup target add wasm32-unknown-unknown --toolchain 1.93.1
make hello-world
```

The command builds the guest and CLI with their committed lockfiles, generates a
real CPU STARK proof, then verifies it in a separate process. It prints
`"output_utf8": "Hello, World!"` and writes the Wasm, context, serialized receipt,
raw proof/verification reports and `report.json` under
`artifacts/fluentbase-hello-world/`.

Build and verify manually:

```sh
cargo build --release --locked --manifest-path examples/fluentbase-hello-world/Cargo.toml \
  --target wasm32-unknown-unknown --target-dir target/fluentbase-hello-world
mkdir -p artifacts/fluentbase-hello-world
cargo run --release --locked -- prove-fluent \
  target/fluentbase-hello-world/wasm32-unknown-unknown/release/fluentbase_hello_world.wasm \
  main 100000 examples/fluentbase-hello-world/context.json artifacts/fluentbase-hello-world/receipt.bin
cargo run --release --locked -- verify-fluent \
  target/fluentbase-hello-world/wasm32-unknown-unknown/release/fluentbase_hello_world.wasm \
  main 100000 examples/fluentbase-hello-world/context.json artifacts/fluentbase-hello-world/receipt.bin
```

`make test` includes an e2e test that rebuilds this guest, checks its import surface,
compares the result/fuel to the canonical interpreter, verifies a serialized proof
in a fresh process and rejects changed invocation input and output bytes.

This proves a bounded fresh frame. It is not a Fluent block or state-transition proof.
