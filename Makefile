.DEFAULT_GOAL := help
BENCH_THREADS ?= 8
POWDR_CHECKOUT ?= artifacts/powdr-app/source
SP1_STF_TARGET_DIR ?= $(CURDIR)/benchmarks/stf-emulation/sp1/host/target
BENCH_ARGS ?=
.PHONY: help build clippy fmt check docs install test test-fast test-proofs check-test-groups fuzz demo bench bench-count bench-general bench-compare bench-app build-bench-app build-bench-openvm build-bench-powdr build-bench-opt bench-opt build-bench-fib32 bench-fib32 e2e e2e-full capacity crypto-full hello-world examples examples-full shared-state stf-kernel bench-continuations build-stf-emulation bench-stf-emulation unified-kernel bench-unified build-bench-unified bench-hashing build-stf-openvm-emulation build-stf-rwasm-emulation build-stf-powdr-emulation bench-interpreters

help:
	@echo "rWasm zkVM"
	@echo "  make build          Check every workspace target"
	@echo "  make check          Build, lint, format and check documentation/test groups"
	@echo "  make test-fast      Canonical-interpreter differential tests"
	@echo "  make test           Full standard execution and real-proof suite"
	@echo "  make test-proofs GROUP=core|state|wasm|syscalls|crypto|apps|stf"
	@echo "  make demo           Prove and verify 17 + 25 = 42"
	@echo "  make examples       Build and prove chess and hash applications"
	@echo "  make bench          Repeated local CPU benchmark (no SP1 required)"
	@echo "  make bench-count    General-path instruction counts"
	@echo "  make bench-general  General-path proof measurements"
	@echo "  make bench-opt      Chess optimization ablations, with fresh verification"
	@echo "  make bench-stf-emulation Native OpenVM aggregation vs SP1 RV32 interpreter"
	@echo "  make bench-hashing  SHA acceleration ablations with real block proofs"
	@echo "  make bench-interpreters Native switches vs interpretation on rWasm, SP1, OpenVM and powdr"
	@echo "  make bench-scaled   Larger compute/storage A -> B -> C cases on all five backends"
	@echo "  make bench-unified  Unified native blocks vs fragment composition and SP1"
	@echo "  make bench-continuations  Matched A -> B -> C with authenticated interruptions"
	@echo "  make bench-fib32    Pure 32-bit Fibonacci, IR/native/powdr comparison"
	@echo "  make bench-app      Same chess app: rWasm, native OpenVM, SP1 and powdr-wasm"
	@echo "  make bench-compare  Matched CPU comparison with the optional SP1 toolchain"
	@echo "  make docs           Build the Rust API documentation"
	@echo "  make install        Install the rwasm-openvm CLI locally"

build:
	cargo check --locked --workspace --all-targets

clippy:
	cargo clippy --locked --workspace --all-targets -- -D warnings

fmt:
	cargo fmt --all --check
	cargo fmt --manifest-path crates/stf/guest/Cargo.toml --check
	cargo fmt --manifest-path crates/stf/unified-guest/Cargo.toml --check
	cargo fmt --manifest-path examples/hello-world/Cargo.toml --check
	cargo fmt --manifest-path examples/apps/guests/Cargo.toml --all --check
	cargo fmt --manifest-path benchmarks/openvm-app/program/Cargo.toml --check
	cargo fmt --manifest-path benchmarks/powdr-app/program/Cargo.toml --check
	cargo fmt --manifest-path benchmarks/fib32/openvm/Cargo.toml --check
	cargo fmt --manifest-path benchmarks/stf-emulation/openvm/program/Cargo.toml --check
	cargo fmt --manifest-path benchmarks/stf-emulation/wasm/program/Cargo.toml --check
	cargo fmt --manifest-path benchmarks/stf-emulation/sp1/program/Cargo.toml --check
	cargo fmt --manifest-path benchmarks/stf-emulation/sp1/host/Cargo.toml --check
	rustfmt --edition 2024 --check benchmarks/powdr-app/adapter.rs
	rustfmt --edition 2024 --check benchmarks/stf-emulation/powdr/adapter.rs

check: build clippy fmt check-test-groups
	python3 scripts/check-docs.py

docs:
	cargo doc --locked --workspace --no-deps

install:
	cargo install --locked --path crates/cli

test: stf-kernel unified-kernel
	cargo test --release --locked --workspace --all-targets

FAST_TESTS := fuzz memory crypto_mixed
test-fast:
	cargo test --release --locked -p rwasm-openvm $(addprefix --test ,$(FAST_TESTS))

PROOF_TESTS_core := proof integer differential control_flow invocation optimizations register_ir compaction fixed_program
PROOF_TESTS_state := store i64 capacity capacity_cli
PROOF_TESTS_wasm := wasm_e2e wasm_cli_e2e
PROOF_TESTS_syscalls := syscall syscall_cli hello_world exec continuation
PROOF_TESTS_crypto := crypto native_modular native_ecc
PROOF_TESTS_stf := stf_execution stf_proof continuations unified native_runtime
PROOF_GROUPS := core state wasm syscalls crypto apps stf
PROOF_PACKAGES_core := -p rwasm-openvm --lib
PROOF_PACKAGES_state := -p rwasm-openvm -p rwasm-openvm-cli
PROOF_PACKAGES_wasm := -p rwasm-openvm -p rwasm-openvm-cli
PROOF_PACKAGES_syscalls := -p rwasm-openvm -p rwasm-openvm-cli
PROOF_PACKAGES_crypto := -p rwasm-openvm
PROOF_PACKAGES_stf := -p rwasm-stf -p rwasm-stf-types --lib

test-proofs: $(if $(filter stf,$(GROUP)),stf-kernel unified-kernel,)
ifeq ($(GROUP),apps)
	$(MAKE) -C examples test
else ifneq ($(filter $(GROUP),$(PROOF_GROUPS)),)
	cargo test --release --locked $(PROOF_PACKAGES_$(GROUP)) $(addprefix --test ,$(PROOF_TESTS_$(GROUP)))
else
	$(error GROUP must be one of: $(PROOF_GROUPS))
endif

GROUPED_TESTS := $(FAST_TESTS) $(PROOF_TESTS_core) $(PROOF_TESTS_state) $(PROOF_TESTS_wasm) $(PROOF_TESTS_syscalls) $(PROOF_TESTS_crypto) $(PROOF_TESTS_stf)
INTEGRATION_TESTS := $(basename $(notdir $(wildcard crates/zkvm/tests/*.rs crates/cli/tests/*.rs crates/stf/tests/*.rs)))
UNGROUPED_TESTS := $(filter-out $(GROUPED_TESTS),$(INTEGRATION_TESTS))
MISSING_TESTS := $(filter-out $(INTEGRATION_TESTS),$(GROUPED_TESTS))
check-test-groups:
ifneq ($(strip $(UNGROUPED_TESTS) $(MISSING_TESTS)),)
	$(error invalid CI groups: ungrouped=$(UNGROUPED_TESTS) missing=$(MISSING_TESTS))
else
	@echo "all integration tests are assigned to a CI group"
endif

fuzz:
	cargo test --release --locked -p rwasm-openvm --test fuzz long_random_modules -- --ignored --nocapture

e2e:
	cargo test --release --locked -p rwasm-openvm -p rwasm-openvm-cli --test wasm_e2e --test wasm_cli_e2e -- --test-threads=1 --nocapture

capacity:
	cargo test --release --locked -p rwasm-openvm -p rwasm-openvm-cli --test capacity --test capacity_cli -- --test-threads=1 --nocapture

e2e-full:
	cargo test --release --locked -p rwasm-openvm --test wasm_e2e every_supported_official_i32_assertion_has_a_real_proof -- --ignored --exact --nocapture

crypto-full:
	cargo test --release --locked -p rwasm-openvm --test crypto every_crypto_import_has_a_real_proof -- --ignored --exact --nocapture

examples:
	$(MAKE) -C examples/apps prove

examples-full:
	$(MAKE) -C examples/apps test-full

hello-world:
	$(MAKE) -C examples/hello-world prove

demo:
	cargo build --release --locked -p rwasm-openvm-cli
	python3 scripts/measure-demo.py

bench:
	cargo build --release --locked -p rwasm-benchmarks
	python3 benchmarks/scripts/compare-zkvms.py --threads $(BENCH_THREADS) $(BENCH_ARGS)

bench-count:
	@RAYON_NUM_THREADS=$(BENCH_THREADS) cargo run --release --locked -p rwasm-benchmarks --bin rwasm-general-bench -- count

bench-general:
	@RAYON_NUM_THREADS=$(BENCH_THREADS) cargo run --release --locked -p rwasm-benchmarks --bin rwasm-general-bench

bench-compare:
	cargo build --release --locked -p rwasm-benchmarks
	python3 benchmarks/scripts/prepare-sp1-bench.py
	cd benchmarks/sp1/program && cargo prove build --locked --output-directory ../../../artifacts/sp1 --elf-name rwasm-interpreter.elf
	cargo build --release --locked --manifest-path benchmarks/sp1/host/Cargo.toml
	python3 benchmarks/scripts/compare-zkvms.py --sp1-binary benchmarks/sp1/host/target/release/rwasm-sp1-bench --sp1-elf artifacts/sp1/rwasm-interpreter.elf --threads $(BENCH_THREADS) $(BENCH_ARGS)

build-bench-app: build-bench-openvm build-bench-powdr
	cargo build --release --locked -p rwasm-benchmarks -p rwasm-openvm-cli
	python3 examples/apps/build.py --output-dir artifacts/app-comparison/build/wasm
	cargo build --release --locked --manifest-path benchmarks/sp1-app/host/Cargo.toml
	benchmarks/sp1-app/host/target/release/build-guest

bench-app: build-bench-app
	python3 benchmarks/scripts/compare-apps.py --threads $(BENCH_THREADS) $(BENCH_ARGS)

build-bench-openvm:
	cargo build --release --locked -p rwasm-benchmarks --bin build-openvm-app --bin openvm-app-bench
	target/release/build-openvm-app

build-bench-powdr:
	RUSTFLAGS='-C link-arg=--export=BENCH_INPUT' cargo build --release --locked --target wasm32-unknown-unknown --manifest-path benchmarks/powdr-app/program/Cargo.toml
	python3 benchmarks/powdr-app/prepare.py --checkout $(POWDR_CHECKOUT)

build-bench-opt: build-bench-openvm
	cargo build --release --locked -p rwasm-benchmarks -p rwasm-openvm-cli
	python3 examples/apps/build.py --output-dir artifacts/app-comparison/build/wasm

bench-opt: build-bench-opt
	python3 benchmarks/scripts/optimize-app.py --threads $(BENCH_THREADS) $(BENCH_ARGS)

build-bench-fib32:
	cargo build --release --locked -p rwasm-benchmarks
	target/release/build-openvm-app fib32
	target/release/rwasm-fib-bench prepare artifacts/fib32/fib32.wasm

bench-fib32: build-bench-fib32
	python3 benchmarks/scripts/compare-fib32.py --threads $(BENCH_THREADS) $(BENCH_ARGS)

stf-kernel:
	cargo build --release --locked -p rwasm-stf --bin build-stf
	target/release/build-stf

shared-state:
	$(MAKE) -C examples/shared-state prove

# Each mode runs in a fresh process; only proof execution, not compilation/keygen, is compared.
bench-continuations: stf-kernel
	cargo build --release --locked -p continuation-comparison
	python3 benchmarks/continuations/run.py $(BENCH_ARGS)

# SP1 is optional: both host and guest retain independent v5.2.4 lockfiles.
build-stf-emulation: stf-kernel
	cargo build --release --locked -p stf-native-comparison
	target/release/stf-native-comparison prepare artifacts/stf/continuation.elf artifacts/stf-emulation/fixture
	CARGO_TARGET_DIR=$(SP1_STF_TARGET_DIR) cargo build --release --locked --manifest-path benchmarks/stf-emulation/sp1/host/Cargo.toml
	$(SP1_STF_TARGET_DIR)/release/build-stf-sp1

bench-stf-emulation: build-stf-emulation
	python3 benchmarks/stf-emulation/run.py --threads $(BENCH_THREADS) --sp1-binary $(SP1_STF_TARGET_DIR)/release/stf-sp1-emulation-host $(BENCH_ARGS)

# One native execution across app switches; only capacity limits split proofs.
unified-kernel:
	cargo build --release --locked -p rwasm-stf --bin build-unified
	target/release/build-unified

build-bench-unified: unified-kernel build-stf-emulation
	cargo build --release --locked -p block-example

bench-unified: build-bench-unified
	python3 benchmarks/unified/run.py --threads $(BENCH_THREADS) --sp1-binary $(SP1_STF_TARGET_DIR)/release/stf-sp1-emulation-host $(BENCH_ARGS)

bench-hashing: unified-kernel
	cargo build --release --locked -p block-example
	python3 benchmarks/hashing/run.py --threads $(BENCH_THREADS) $(BENCH_ARGS)

build-stf-openvm-emulation:
	cargo build --release --locked -p stf-native-comparison -p stf-openvm-emulation-host
	target/release/stf-native-comparison prepare artifacts/stf/continuation.elf artifacts/stf-emulation/fixture
	target/release/build-stf-openvm

build-stf-rwasm-emulation:
	cargo build --release --locked -p stf-native-comparison -p stf-rwasm-emulation-host
	target/release/stf-native-comparison prepare artifacts/stf/continuation.elf artifacts/stf-emulation/fixture
	cargo build --release --locked --target wasm32-unknown-unknown --manifest-path benchmarks/stf-emulation/wasm/program/Cargo.toml --target-dir target/stf-rwasm-emulation
	cp target/stf-rwasm-emulation/wasm32-unknown-unknown/release/stf_rwasm_emulation_program.wasm artifacts/stf-emulation/emulation.wasm

build-stf-powdr-emulation: build-stf-rwasm-emulation
	cargo build --release --locked -p stf-native-comparison --bin prepare-wasmi
	target/release/prepare-wasmi artifacts/stf-emulation/fixture artifacts/stf-emulation/fixture-wasmi
	RUSTFLAGS='-C link-arg=--export=BENCH_INPUT -C link-arg=--export=BENCH_OUTPUT' cargo build --release --locked --target wasm32-unknown-unknown --manifest-path benchmarks/stf-emulation/wasm/program/Cargo.toml --features powdr --target-dir target/stf-powdr-emulation
	cp target/stf-powdr-emulation/wasm32-unknown-unknown/release/stf_rwasm_emulation_program.wasm artifacts/stf-emulation/emulation-powdr.wasm
	RUSTFLAGS='-C link-arg=--export=BENCH_INPUT -C link-arg=--export=BENCH_OUTPUT' cargo build --release --locked --target wasm32-unknown-unknown --manifest-path benchmarks/stf-emulation/wasm/program/Cargo.toml --features wasmi --target-dir target/stf-wasmi-emulation
	cp target/stf-wasmi-emulation/wasm32-unknown-unknown/release/stf_rwasm_emulation_program.wasm artifacts/stf-emulation/emulation-wasmi.wasm
	python3 benchmarks/powdr-app/prepare.py --checkout $(POWDR_CHECKOUT) --stf

bench-interpreters: unified-kernel build-stf-openvm-emulation build-stf-powdr-emulation build-stf-emulation
	cargo build --release --locked -p block-example
	python3 benchmarks/stf-emulation/compare-vms.py --threads $(BENCH_THREADS) --sp1-binary $(SP1_STF_TARGET_DIR)/release/stf-sp1-emulation-host $(BENCH_ARGS)

.PHONY: build-bench-scaled bench-scaled
build-bench-scaled:
	python3 benchmarks/stf-emulation/scaled.py build --sp1-target-dir $(SP1_STF_TARGET_DIR) --powdr-checkout $(POWDR_CHECKOUT)

bench-scaled: build-bench-scaled
	python3 benchmarks/stf-emulation/scaled.py run --threads $(BENCH_THREADS) --sp1-target-dir $(SP1_STF_TARGET_DIR) $(BENCH_ARGS)
