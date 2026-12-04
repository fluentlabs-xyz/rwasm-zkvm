# Wasm end-to-end tests

The suite exercises validated binary Wasm through the canonical rWasm compiler, native OpenVM lowering, real STARK proving, receipt serialization and verification. It combines pinned upstream assertions with local CLI scenarios. It requires the normal Rust toolchain only; tests do not fetch a testsuite, run a guest compiler or use a network/mock prover.

```sh
make e2e        # all upstream execution checks, per-export real proofs, CLI scenarios
make e2e-full   # additionally prove every supported upstream assertion
```

`make test` includes the standard e2e tests alongside the existing lowerer and proof tests. The expensive all-vector proof test is ignored by default and enabled only by `make e2e-full`. The CI workflow runs standard coverage on pushes to `devel` and pull requests; its manual `full_proofs` option enables the complete proof run.

## Official vectors

[`upstream/i32.wast`](upstream/i32.wast) is copied verbatim from [WebAssembly/testsuite at `9caf65f`](https://github.com/WebAssembly/testsuite/blob/9caf65f18b7769027564a44649a3c54ed7488d40/i32.wast). Its Apache license is retained. [`upstream/manifest.json`](upstream/manifest.json) pins the revision, SHA-256 and exact assertion counts for each export.

| Coverage | Assertions |
|---|---:|
| Supported i32 invocations, compared with upstream golden values and canonical execution | 374 |
| Unsupported i32 invocations | 0 |
| Invalid Wasm modules, required to fail independent Wasm validation | 83 |
| Malformed modules, required to fail encoding/decoding | 2 |
| Supported exports with default real-proof round trips | 31 |
| Supported invocations proved by `make e2e-full` | 374 |

The upstream file defines 31 functions in one module. The original regression adapter isolates each exported function before compiling it. The backend now also accepts multiple internal functions. It first validates the original module and enforces a strict stateless projection rule: every module field must be an exported, defined function, and every instruction must be an approved local-read/i32 operation with no calls, memory, globals, tables or references to another function. It then retains the selected function without changing its body, type, local names, inputs or expected values.

The 374-vector inventory covers isolated upstream functions. A separate regression test executes and proves the original 31-function module without projection for signed division overflow, signed remainder and multiplication. Neither suite claims full Wasm conformance. Stateful scripts, linking, module registration and unknown directives fail the harness rather than being silently skipped. All 31 exports, including division/remainder and their golden traps, must execute; any regression fails. Pin hashes and per-export counts prevent accidental coverage loss. Adding support for a previously rejected export requires reviewing its classification in the manifest.

The standard proof test deterministically chooses the last assertion for every supported export. The full proof mode proves every supported invocation. Each proof is serialized, decoded and verified against its canonical invocation. Both modes use the production CPU proof parameters.

## CLI and local scenarios

[`cases.json`](cases.json) describes twenty independent invocations covering wrapping addition/multiplication, exact/insufficient fuel, mixed integer operations, unaligned memory, signed narrow loads, page bounds, overflowing addresses, unreachable traps zero-page memory, branches, loops, globals, growth, bulk memory, i64 division and indirect-call traps. Golden result/trap values are checked against canonical execution before proving; the complete result/status/fuel outcome must match after verification.

The CLI test encodes each fixture to an actual `.wasm` file, launches `rwasm-openvm prove`, then launches a separate `rwasm-openvm verify` process. Traps must produce valid proofs and successful verifier exits. Six adversarial verifier cases cover changed inputs with the same result, changed fuel, changed code with the same computation, forged result claims, truncated receipts and trailing bytes. A valid host-import program and a malformed binary must fail normally without writing a receipt.

Each scenario is a fresh instance. These fixtures do not imply persistent memory across independent invocations. The test compiles both CLI binaries through Cargo and uses a unique artifact directory, so concurrent runs do not overwrite receipts.

## Reports and failures

Reports are written under ignored `artifacts/e2e/`:

- `upstream-coverage.json`: exact execution/rejection/invalid/malformed counts.
- `upstream-proof-sample.json`: the upstream lines and inputs proved by the standard suite.
- `upstream-full-proofs.json`: the all-vector proof count and upstream fingerprint.
- `cli-summary.json`: golden scenarios, canonical outcomes, proof hashes and separate-process verification.
- `cli-run-*/`: binary Wasm fixtures, serialized receipts and adversarial artifacts from successful CLI runs.

Assertion failures identify the upstream line or local scenario. These are correctness reports, not throughput benchmarks. The optional SP1 interpreter benchmark remains separate and its fixed allowlist does not automatically include this corpus.

The Rust differential/proof suites additionally cover recursive call/operand stack limits, dynamic fuel borrowing, passive data/elements and repeated drops, overlapping memory/table copies, cross-table copies, null/bad-signature/out-of-bounds indirect calls, tail calls, i64 snippets and 128-bit carries/borrows/products. A pinned 94-entry base-ISA inventory requires all 92 pure variants to be classified as supported and both host-call variants to be rejected. Classification is separate from execution vectors and proof counts.
