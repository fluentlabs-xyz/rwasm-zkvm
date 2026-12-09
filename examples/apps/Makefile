ROOT := ../..
ZKVM := $(abspath $(ROOT)/target/release/rwasm-openvm)
RUNNER := $(ROOT)/target/release/apps
OUTPUT := $(abspath $(ROOT)/artifacts/apps)

.PHONY: build host guests prove chess hashes test test-full fmt clippy

build: host guests

host:
	cargo build --release --locked -p rwasm-openvm-cli --bin rwasm-openvm -p apps --bin apps

guests:
	python3 build.py --output-dir $(OUTPUT)/wasm

prove: host
	$(RUNNER) --zkvm $(ZKVM) --output-dir $(OUTPUT)/demo

chess: host
	$(RUNNER) --app chess --zkvm $(ZKVM) --output-dir $(OUTPUT)/chess

hashes: host
	$(RUNNER) --app hashes --zkvm $(ZKVM) --output-dir $(OUTPUT)/hashes

test: host
	ZKVM=$(ZKVM) cargo test --release --locked -p apps --all-targets -- --nocapture

test-full: host
	ZKVM=$(ZKVM) cargo test --release --locked -p apps --test proofs every_application_case_has_a_real_proof -- --ignored --exact --nocapture

fmt:
	cargo fmt --package apps --check
	cargo fmt --manifest-path guests/Cargo.toml --all --check

clippy:
	cargo clippy --locked -p apps --all-targets -- -D warnings
