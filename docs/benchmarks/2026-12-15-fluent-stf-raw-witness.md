# Raw bytecode witnesses and verified-code execution

Naming note: the historical internal fixture ID `fluent-block` in this report and its raw evidence refers to **EVM Block**, now stored as `evm-block`. The new **Fluent Block** fixture contains eight direct rWasm contract calls and has separate measurements.

Fresh compressed CPU proofs of the same five full core-STF blocks on native rWasm interruptions and RISC-V OpenVM General. Both new rows consume identical raw-v1 witness bytes. The preceding benchmark used legacy transport for the same blocks. All public prefixes, state and receipt roots, gas and rollback expectations are preserved. Eight Rayon threads, one prover at a time, one sample per cell.

| Fixture | Previous interruptions | Raw interruptions | Previous RV32 General | Raw RV32 General | New speedup |
|---|---:|---:|---:|---:|---:|
| empty | 20.06 s | 20.94 s | 21.21 s | 21.02 s | 1.00× |
| transfer-10 | 802.18 s | 790.84 s | 860.60 s | 802.93 s | 1.02× |
| nested-abc | 687.93 s | 394.20 s | 946.98 s | 849.13 s | 2.15× |
| rwasm-storage | 94.66 s | 99.04 s | 99.54 s | 96.62 s | 0.98× |
| EVM Block | 1,209.03 s | 956.77 s | 1,558.35 s | 1,446.44 s | 1.51× |

Times exclude discovery, executable preparation, key generation and verification. Every new proof was verified in a fresh process. Small single-sample differences are not statistically established speedups. Existing OpenVM, crypto, security parameters and eight-thread CPU configuration are preserved.

## Mixed EVM Block

The same eight signed transactions consume 194,158 gas and exercise six application entries, thirteen interruptions and thirteen resumptions. EVM code continues to be interpreted by the historical Wasm EVM runtime; native interruptions remove the outer rWasm interpreter.

| Metric | Previous interruptions | Raw interruptions | Previous RV32 General | Raw RV32 General |
|---|---:|---:|---:|---:|
| Executed instructions | 164,500,722 | 129,471,820 | 208,523,764 | 191,678,784 |
| Segments | 25 | 20 | 33 | 31 |
| Static program instructions | 1,890,332 | 1,899,346 | 994,450 | 1,003,450 |

## Implementation and compatibility

Fluent STF adds a bounded, versioned raw-bytecode witness while retaining the original input serde and legacy decoder. Parsed rWasm modules are no longer serialized back into raw bytes during the new decode path. Raw bytes and decoded modules remain bound inside immutable Fluentbase `VerifiedCode` handles. Runtime methods have legacy-compatible default implementations. A scoped catalogue lets existing callers use verified handles and reuse hashes for the identical immutable allocation; address and system privileges remain separate.

The decoder rejects unsupported versions, trailing data, oversized code/catalogues and malformed rWasm. The parent-state code hash still authenticates which module an account can execute. Chain admission, gas/fuel accounting, rollback, journal routing and root-only resume are preserved. The production SP1 client decoder accepts both formats; SP1 proving was not rerun in this comparison. REVM persisted serialization is unchanged.

## Execution profile

| Region | Instructions | Share |
|---|---:|---:|
| application-0 | 997,009 | 0.7701% |
| application-1 | 1,297 | 0.0010% |
| bridge | 58,390 | 0.0451% |
| root | 128,415,124 | 99.1838% |

These are per-PC execution frequencies, not percentages of proving time. The raw JSON retains function counts and every segment trace height.

## Validation and local revisions

Ten raw-format proofs and an additional legacy-format rwasm-storage proof passed independent verification. The real raw receipt rejected changed invocation fields, suspended memory, replayed resumes and trailing proof bytes. Canonical and native fixture suites checked equivalent state/receipts/gas, including the mixed block and its rollback. Build, lint and formatting checks passed for the changed scopes. Full `make test`, production SP1 rebuilding and remote CI were not run.

Fluentbase: `cfea1af463bb9047fb0058295c514384b284da8c`. Fluent STF: `3317c908b83b50335a191d74e3d7cf21f2cff24e`. Commits and dependencies are local until published. The benchmark remains an offline core-STF integration, excluding DA/KZG, Nitro and production chain deployment.

[Raw measurements, verification and source fingerprints](2026-12-15-fluent-stf-raw-witness.json) · [Previous bridge optimization](2026-12-15-fluent-stf-bridge-optimized.md) · [Reproduction](../../benchmarks/fluent-stf/README.md#raw-bytecode-witnesses)
