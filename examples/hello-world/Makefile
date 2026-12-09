.PHONY: build prove test fmt

build:
	cargo build --release --locked --target wasm32-unknown-unknown --target-dir ../../target/hello-world

prove:
	python3 ../../scripts/prove-hello-world.py

test:
	cargo test --release --locked --manifest-path ../../Cargo.toml -p rwasm-openvm-cli --test hello_world

fmt:
	cargo fmt --check
