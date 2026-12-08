.PHONY: build clippy test test-fast test-proofs check-test-groups fuzz demo fmt bench e2e e2e-full capacity crypto-full hello-world examples examples-full

build:
	cargo check --locked --workspace --all-targets

clippy:
	cargo clippy --locked --workspace --all-targets -- -D warnings

test:
	cargo test --release --locked --workspace --all-targets

# Execution-only checks against the canonical interpreter. No STARK proof is generated, so
# this takes seconds; CI runs it before the proof shards.
FAST_TESTS := fuzz memory crypto_mixed
test-fast:
	cargo test --release --locked -p rwasm-openvm $(addprefix --test ,$(FAST_TESTS))

# Proof-generating tests, split into shards that CI runs in parallel:
#   make test-proofs GROUP=core
PROOF_TESTS_core := proof integer differential control_flow invocation
PROOF_TESTS_state := store i64 capacity capacity_cli
PROOF_TESTS_wasm := wasm_e2e wasm_cli_e2e
PROOF_TESTS_fluent := fluent fluent_cli hello_world
PROOF_TESTS_crypto := crypto
PROOF_GROUPS := core state wasm fluent crypto apps
test-proofs:
ifeq ($(GROUP),apps)
	$(MAKE) -C examples test
else ifeq ($(GROUP),core)
	cargo test --release --locked -p rwasm-openvm --lib $(addprefix --test ,$(PROOF_TESTS_core))
else ifneq ($(filter $(GROUP),$(PROOF_GROUPS)),)
	cargo test --release --locked -p rwasm-openvm $(addprefix --test ,$(PROOF_TESTS_$(GROUP)))
else
	$(error GROUP must be one of: $(PROOF_GROUPS))
endif

# Every integration test file must belong to the fast set or to one proof shard. Otherwise a
# new test file would never run in CI.
GROUPED_TESTS := $(FAST_TESTS) $(PROOF_TESTS_core) $(PROOF_TESTS_state) $(PROOF_TESTS_wasm) $(PROOF_TESTS_fluent) $(PROOF_TESTS_crypto)
UNGROUPED_TESTS := $(filter-out $(GROUPED_TESTS),$(basename $(notdir $(wildcard tests/*.rs))))
check-test-groups:
ifneq ($(strip $(UNGROUPED_TESTS)),)
	$(error tests not assigned to a CI group: $(UNGROUPED_TESTS))
else
	@echo "all integration tests are assigned to a CI group"
endif

# Long differential run with sampled real proofs. RWASM_FUZZ_SEED, RWASM_FUZZ_MODULES and
# RWASM_FUZZ_PROVE_EVERY override the defaults.
fuzz:
	cargo test --release --locked --test fuzz long_random_modules -- --ignored --nocapture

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
