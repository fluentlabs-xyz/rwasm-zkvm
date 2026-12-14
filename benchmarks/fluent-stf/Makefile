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
