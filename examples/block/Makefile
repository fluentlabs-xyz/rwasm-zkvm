ROOT := ../..
TRANSACTIONS ?= 1
OUT ?= $(ROOT)/artifacts/unified/example
TRACE_MIB ?=
.PHONY: build execute profile prove verify test
build:
	$(MAKE) -C $(ROOT) unified-kernel
	cd $(ROOT) && cargo build --release --locked -p block-example
execute: build
	$(ROOT)/target/release/block-example execute $(ROOT)/artifacts/stf/unified.elf $(OUT) $(TRANSACTIONS) $(TRACE_MIB)
profile: build
	$(ROOT)/target/release/block-example profile $(ROOT)/artifacts/stf/unified.elf $(OUT) $(TRANSACTIONS) $(TRACE_MIB)
prove: build
	$(ROOT)/target/release/block-example prove $(ROOT)/artifacts/stf/unified.elf $(OUT) $(TRANSACTIONS) $(TRACE_MIB)
verify: build
	$(ROOT)/target/release/block-example verify $(ROOT)/artifacts/stf/unified.elf $(OUT) $(TRANSACTIONS) $(TRACE_MIB)
test:
	$(MAKE) -C $(ROOT) unified-kernel
	cd $(ROOT) && cargo test --release --locked -p rwasm-stf --test unified
