# Optional preprocessed AIRs in recursion

Source: OpenVM `crates/recursion` at revision
`05f3b73e7294fbb6d38155abafc98f1fe2bcfb73` (2.1.0), under the accompanying
MIT and Apache-2.0 licenses. Dependencies are resolved to the pinned upstream
workspace versions because this copy is outside that workspace.

Only `src/proof_shape/proof_shape/air.rs` differs from the upstream Rust source.
The [exact diff](PATCH.diff) and [source hashes](SOURCE.json) are recorded locally:

- Check a preprocessed AIR's fixed height only when it is present. Absent AIRs
  continue to require zero height and log-height.
- Advance commitment indices for present AIRs; absent AIRs preserve the index.
  Separate presence cases preserve the existing constraint-degree limit.

The original circuit simultaneously requires absent preprocessed AIRs to have
height zero and their fixed nonzero height. Its commitment-index progression also
counts an absent preprocessed commitment. These reject fixed-code region omission.
Included AIRs retain their exact committed heights, widths, transcript and opening
checks. Required-AIR and code-fetch checks remain enforced.

This changes recursion circuit identity. Reconstruct expected keys and baselines;
regenerate compressed proofs with this source. The root fixed-program integration
suite checks application proofs, omitted regions, direct leaf constraints,
compressed proofs, independently reconstructed baselines, changed invocations,
changed code and altered public values. CPU validation is required; CUDA is not
validated here.
