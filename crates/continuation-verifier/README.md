# Continuation verifier adapter

CPU-only adaptation of OpenVM's pinned deferred STARK verifier. See [NOTICE](NOTICE)
and [LICENSE](LICENSE) for upstream provenance.

Changes relative to revision `05f3b73e7294fbb6d38155abafc98f1fe2bcfb73`:

- Accept native suspension (`is_terminate = 0`, suspend exit code) as well as successful completion.
- Append all 28 authenticated `VmPvs` fields to deferred output before the final user public values.
- Shift the public-value output bus offsets and trace generation to match that layout.
- Omit GPU and upstream fixture integration code; keep the CPU prover and SDK deferral interface.

The root kernel validates boundary policy and chaining. This crate does not select
approved application code or authorize resumes. Whole-frame proofs use the original
upstream verifier. Both are tested through real recursive STF proof tests.
