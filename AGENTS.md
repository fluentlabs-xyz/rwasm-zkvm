# rwasm-zkvm

Standalone native rWasm proving experiments on OpenVM for FLU-1824.

- Use Conventional Commit messages and PR titles.
- Protect unrelated local changes; check `git status --short` before editing and reporting.
- Pin canonical rWasm and OpenVM revisions, and commit `Cargo.lock`.
- Validate with `make build`, `make clippy`, `make test`, and `make fmt`.
- Add meaningful canonical-interpreter differential and adversarial proof tests when expanding semantics.
- Reject unsupported operations explicitly. Do not silently fall back to another engine.
- The verifier must derive the executable commitment from the expected canonical invocation.
- Distinguish lowering/execution tests, real proofs, comparative benchmarks, and production readiness.
- Keep local work local unless publication is requested. Do not push, open a PR, or update Linear without authorization.
