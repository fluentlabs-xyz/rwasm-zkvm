ROOT := ../..
OUTPUT := $(abspath $(ROOT)/artifacts/nested-exec)
RUNNER := $(abspath $(ROOT)/target/release/nested-exec)
.PHONY: build prove verify test
build:
	cargo build --release --locked -p nested-exec
prove: build
	$(RUNNER) prove $(OUTPUT)
	$(RUNNER) verify $(OUTPUT)
verify: build
	$(RUNNER) verify $(OUTPUT)
test:
	cargo test --release --locked -p rwasm-openvm --test exec -- --nocapture
