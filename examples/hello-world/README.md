# Hello world

This Rust application uses `StatelessAPI` and `stateless_entrypoint!` to write
`Hello, World!`. Its input is raw bytes, without a blockchain context header.
The SDK revision and guest dependencies are pinned in the manifest and lockfile.

```rust
pub fn hello_world(mut sdk: impl StatelessAPI) {
    sdk.write(b"Hello, World!");
}
stateless_entrypoint!(hello_world);
```

With Rust 1.93.1 and its `wasm32-unknown-unknown` target installed, run from this
folder:

```sh
make build   # compile the guest to Wasm
make prove   # generate a real STARK receipt and verify it in a fresh process
make test    # prove, compare against the interpreter and reject tampered input/output
```

The proof command writes Wasm, context, receipt and reports under
`artifacts/hello-world/` and prints `"output_utf8": "Hello, World!"`.
It proves a bounded fresh invocation with raw input/output; storage, nested
execution and authenticated chain state are outside this example.
