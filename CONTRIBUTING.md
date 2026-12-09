# Contributing

Base work on current `devel`, preserve unrelated working changes, and keep each
change focused. Use Conventional Commits for commit messages and PR titles.

1. Read the [architecture](docs/architecture/overview.md) and the
   [proof statement](docs/security/soundness.md) before changing proof semantics.
2. Follow the [development guide](docs/guides/development.md) for setup and test groups.
3. Run `make check`, `make test-fast` and the affected real-proof groups. Run
   `make test` for a workspace-wide refactor or release candidate.
4. Keep canonical compiler/OpenVM revisions and committed lockfiles synchronized.
5. Update API, CLI and example docs when behavior or file locations change.

Every supported semantic path must agree with the canonical interpreter, including
traps, exact fuel, error precedence and memory mutation. Unsupported inputs must
fail explicitly. A host-computed result or successful emulation is not a proof.

For performance changes, retain raw samples, source fingerprints, versions,
hardware, proof parameters and timing boundaries. Report verified proofs only and
keep execution, proving, verification, setup and whole-process measurements distinct.
Historical results must remain labeled with their measured source snapshot.

The shared-state example and STF proof shard build a native RV32 kernel using
OpenVM's pinned `nightly-2026-02-28` toolchain and `rust-src`. `make stf-kernel`
checks the locked guest dependencies and builds the approved local artifact.
Run `make test-proofs GROUP=stf` for native execution, journal and recursive-proof
tests, or `make -C examples/shared-state prove` for the standalone demonstration.
