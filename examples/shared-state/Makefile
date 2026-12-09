ROOT := ../..
OUTPUT := $(abspath $(ROOT)/artifacts/stf)
RUNNER := $(abspath $(ROOT)/target/release/shared-state)
BUILDER := $(abspath $(ROOT)/target/release/build-stf)
.PHONY: build prove verify test
build:
	cargo build --release --locked -p rwasm-stf --bin build-stf -p shared-state
	$(BUILDER)
prove: build
	$(RUNNER) prove $(OUTPUT)
	$(RUNNER) verify $(OUTPUT)
verify:
	cargo build --release --locked -p shared-state
	$(RUNNER) verify $(OUTPUT)
test: build
	STF_KERNEL=$(OUTPUT)/kernel.elf cargo test --release --locked -p rwasm-stf --test stf_proof -- --nocapture
