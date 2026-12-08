.PHONY: build clippy test demo fmt bench e2e e2e-full capacity crypto-full hello-world examples examples-full

build:
	cargo check --locked --workspace --all-targets

clippy:
	cargo clippy --locked --workspace --all-targets -- -D warnings

test:
	cargo test --release --locked --workspace --all-targets

e2e:
	cargo test --release --locked --test wasm_e2e --test wasm_cli_e2e -- --test-threads=1 --nocapture

capacity:
	cargo test --release --locked --test capacity --test capacity_cli -- --test-threads=1 --nocapture

e2e-full:
	cargo test --release --locked --test wasm_e2e every_supported_official_i32_assertion_has_a_real_proof -- --ignored --exact --nocapture

crypto-full:
	cargo test --release --locked --test crypto every_crypto_import_has_a_real_proof -- --ignored --exact --nocapture

examples:
	$(MAKE) -C examples/apps prove

examples-full:
	$(MAKE) -C examples/apps test-full

hello-world:
	python3 scripts/prove-hello-world.py

demo:
	cargo build --release --locked
	python3 scripts/measure-demo.py

fmt:
	cargo fmt --all --check
	cargo fmt --manifest-path examples/hello-world/Cargo.toml --check
	cargo fmt --manifest-path examples/apps/guests/Cargo.toml --all --check

bench:
	cargo build --release --locked --bin rwasm-native-bench
	python3 scripts/prepare-sp1-bench.py
	cd benchmarks/sp1/program && cargo prove build --locked --output-directory ../../../artifacts/sp1 --elf-name rwasm-interpreter.elf
	cargo build --release --locked --manifest-path benchmarks/sp1/host/Cargo.toml
	python3 scripts/compare-zkvms.py --sp1-binary benchmarks/sp1/host/target/release/rwasm-sp1-bench --sp1-elf artifacts/sp1/rwasm-interpreter.elf
