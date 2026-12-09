# rwasm-zkvm

Native rWasm proving and verification on OpenVM.

- `crates/zkvm` owns compiler/lowering/prover semantics and library tests.
- `crates/stf-types` owns the shared no-std storage-transition semantics and generated SDK ABI constants.
- `crates/continuation-verifier` adapts the pinned OpenVM deferred verifier; record circuit changes in its NOTICE.
- `crates/stf` owns native frame scheduling, the recursive proof bridge and the native verification guest.
- `crates/cli` owns the CLI and fresh-process integration tests.
- `benchmarks/native` owns native benchmark runners; optional SP1 integrations stay isolated.
- `examples` owns real guest crates and their Makefiles.
- `docs` groups guides, architecture, references, security and measured results.
- Host dependencies inherit root workspace pins. Keep guest lockfiles separate.

- Use Conventional Commit messages and PR titles.
- Protect unrelated local changes; check `git status --short` before editing and reporting.
- Pin canonical rWasm and OpenVM revisions, and commit `Cargo.lock`.
- Validate with `make build`, `make clippy`, `make test`, and `make fmt`.
- Add meaningful canonical-interpreter differential and adversarial proof tests when expanding semantics.
- Reject unsupported operations explicitly. Do not silently fall back to another engine.
- The verifier must derive the executable commitment from the expected canonical invocation.
- Distinguish lowering/execution tests, real proofs, comparative benchmarks, and production readiness.
- Keep local work local unless publication is requested. Do not push, open a PR, or update Linear without authorization.
