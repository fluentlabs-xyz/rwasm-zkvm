SAMPLES ?= 3
THREADS ?= 8
OUTPUT ?= ../../artifacts/fluent-stf/bench
.PHONY: bench test
bench:
	python3 run.py --samples $(SAMPLES) --threads $(THREADS) --output $(OUTPUT)
test:
	RUSTC_WRAPPER= cargo +stable test --locked --offline -p rwasm-stf --test native_runtime

.PHONY: build proof-bench
build:
	RUSTC_WRAPPER= CARGO_TARGET_DIR=$(abspath ../../target) cargo +stable build --release --locked --offline --manifest-path host/Cargo.toml --bins
	../../target/release/build-native-stf
proof-bench:
	python3 run-proofs.py --samples $(SAMPLES) --threads $(THREADS) --output $(OUTPUT)

.PHONY: build-general matrix
build-general:
	python3 prepare-general.py
	RUSTC_WRAPPER= CARGO_TARGET_DIR=$(abspath ../../target) cargo +1.96.0 build --release --locked --offline --manifest-path host/Cargo.toml --bins
	../../target/release/build-general-stf
	python3 build-general-wasm.py
matrix:
	python3 run-matrix.py --threads $(THREADS) --output $(OUTPUT) $(MATRIX_ARGS)
