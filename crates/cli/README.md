# rwasm-openvm CLI

Build with `cargo build --release --locked -p rwasm-openvm-cli` from the workspace
root, or install locally with `make install`.

The executable is named `rwasm-openvm`. It provides `demo`, `prove`, `verify`,
`prove-fluent` and `verify-fluent`, plus `--help` and `--version`.
The command guide lives at [docs/guides/cli.md](../../docs/guides/cli.md).

This crate owns the fresh-process proof verification tests. Compiler, lowerer and
prover semantics live in the separate `rwasm-openvm` library crate.
