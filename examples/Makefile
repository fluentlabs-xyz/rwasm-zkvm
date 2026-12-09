.PHONY: build prove chess hashes hello-world nested-exec shared-state test test-full fmt clippy

build prove chess hashes test test-full fmt clippy:
	$(MAKE) -C apps $@

hello-world:
	$(MAKE) -C hello-world prove

nested-exec:
	$(MAKE) -C nested-exec prove

shared-state:
	$(MAKE) -C shared-state prove
