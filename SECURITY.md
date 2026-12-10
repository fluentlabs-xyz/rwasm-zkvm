# Security model

The project generates and verifies real CPU STARK proofs with OpenVM's production
App parameter constructor. The rWasm semantic lowering has not received an
independent security audit. Use the exact supported execution profile and resource
policy when evaluating an integration.

The verifier reconstructs canonical compilation, lowering, executable commitment,
invocation memory and verifier configuration from expected data. It authenticates
public outcomes against proved memory. It must never trust receipt-supplied code
identities, keys, invocation values or output claims.

See the [proof statement](docs/security/soundness.md) for domains, memory/public
layouts, terminal status, fuel semantics and cryptographic assumptions. The
[opcode inventory](docs/reference/opcodes.md), [syscall profile](docs/reference/syscalls.md)
and [resource policies](docs/reference/limits.md) define the supported envelope.

Compiler, dependency, layout, parameter and statement-domain changes are verifier
changes. Keep exact pins and lockfiles; regenerate receipts when reconstruction
changes. Historical benchmark receipts are not a compatibility guarantee.

The [recursive STF storage kernel](docs/guides/stf.md) verifies app proofs and
authenticated snapshot transitions inside a native scheduler proof. Settlement
wrappers and integration with the chain state backend remain separate work. Floating
point and the guest `_resume` import remain unsupported. Storage is available only
through the explicit STF snapshot profile. [Stateless nested calls](docs/guides/stateless-exec.md)
require verification of the entire proof bundle against an independently supplied
module catalog; a conditional caller proof alone does not authenticate its children.
Never substitute interpreter execution or a mock constraint check for successful cryptographic verification.

The [unified block profile](docs/guides/unified-blocks.md) additionally trusts the
verifier's deterministic native linker and frame-address translation. One combined
proof authenticates app computations, protected switch state and the native STF
audit. Witnessed response records gain validity only through these constraints;
host discovery is not an authority. Capacity segments must preserve the complete
global memory root and PC. This profile remains unaudited and uses the same bounded
snapshot/state and external transaction-authentication scope as the STF kernel.

Report suspected vulnerabilities privately to the repository maintainers through
an existing private contact before sharing exploit details in public issues.
