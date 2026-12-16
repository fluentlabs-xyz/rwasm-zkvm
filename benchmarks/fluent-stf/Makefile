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
	../../target/release/build-native-stf --field-signatures
proof-bench:
	python3 run-proofs.py --samples $(SAMPLES) --threads $(THREADS) --output $(OUTPUT)

.PHONY: build-general matrix
build-general:
	python3 prepare-general.py
	RUSTC_WRAPPER= CARGO_TARGET_DIR=$(abspath ../../target) cargo +1.96.0 build --release --locked --offline --manifest-path host/Cargo.toml --bins
	../../target/release/build-general-stf
	../../target/release/build-general-stf --field-signatures
	python3 build-general-wasm.py
	python3 build-general-wasm.py --field-signatures
matrix:
	python3 run-matrix.py --threads $(THREADS) --output $(OUTPUT) $(MATRIX_ARGS)

.PHONY: signature-tests
signature-tests:
	RUSTC_WRAPPER= CARGO_TARGET_DIR=$(abspath ../../target) cargo +1.96.0 build --release --locked --offline --manifest-path host/Cargo.toml --bins
	../../target/release/build-native-stf --signature-tests
	../../target/release/build-native-stf --signature-tests --field-signatures
	python3 build-general-wasm.py --signature-tests
	python3 build-general-wasm.py --signature-tests --field-signatures
	RUSTC_WRAPPER= RAYON_NUM_THREADS=$(THREADS) CARGO_TARGET_DIR=$(abspath ../../target) cargo +1.96.0 test --release --locked --offline --manifest-path host/Cargo.toml --test signature_recovery -- --ignored --test-threads=1

.PHONY: specialized-tests
specialized-tests:
	RUSTC_WRAPPER= RAYON_NUM_THREADS=$(THREADS) CARGO_TARGET_DIR=$(abspath ../../target) cargo +1.96.0 test --release --locked --offline --manifest-path ../../Cargo.toml -p rwasm-openvm --test fixed_program -- --test-threads=1
	RUSTC_WRAPPER= RAYON_NUM_THREADS=$(THREADS) CARGO_TARGET_DIR=$(abspath ../../target) cargo +1.96.0 test --release --locked --offline --manifest-path host/Cargo.toml --lib app_profile
