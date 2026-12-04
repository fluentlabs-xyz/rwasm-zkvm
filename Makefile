.PHONY: build clippy test demo fmt

build:
	cargo check --locked --all-targets

clippy:
	cargo clippy --locked --all-targets -- -D warnings

test:
	cargo test --release --locked --all-targets

demo:
	cargo build --release --locked
	python3 scripts/measure-demo.py

fmt:
	cargo fmt --all --check
