# Fixed-code STF circuit experiment

The `rwasm-specialized` full-STF benchmark freezes the lowered STF instruction image
into the application verification key. It specializes instruction fetching. Arithmetic,
memory, control-flow transitions, crypto and application interpretation still use the
existing OpenVM circuits. It does not yet compile STF basic blocks into bespoke
arithmetic AIRs.

## Code identity and proof work

`FixedProgram::new` takes the expected native program and a region-size policy. The
full-STF profile uses regions of 1,048,576 defined instructions. Each region has an AIR
with preprocessed columns containing its original PCs, opcodes and operands. These
columns are committed during key generation and authenticated by the selected VK.
Code holes keep their original PCs. Changing code or region boundaries changes the VK.

During proving, a region receives one execution-frequency column. A region with no
instruction fetches is omitted. An included region retains its full padded height;
this optimization is at region granularity, not individual-instruction granularity.
The program bus still binds every fetched instruction to its exact committed PC and
operands. Padding frequencies are constrained to zero.

The ordinary program AIR remains as a two-row identity marker for OpenVM's segment
and aggregation ABI. Its frequencies are constrained to zero, so it cannot authorize
any instruction. The expected application VK supplies executable code identity.
The marker commitment alone is deliberately insufficient to identify an STF.
Always select the expected VK/app-VM commitment and reconstruct the executable's
initial-memory commitment; never accept either from an untrusted receipt.

Initial memory and invocation binding, transaction gas, memory isolation and trap
semantics are unchanged. The fixed image can be reused across invocations that
produce the same native instructions. The ordinary compiler and prover APIs retain
their default general-purpose circuit configuration.

## Recursion integration

The pinned recursion circuit checks a preprocessed AIR's fixed height even when the
AIR is absent, while separately requiring absent AIRs to have height zero. This
rejects omitted fixed-code regions. The vendored presence fix gates only that
fixed-height equality on `is_present` and advances commitment indices only for included
AIRs. The present/absent bookkeeping cases retain the original degree bound. Included
AIRs still have to match the VK's
preprocessed height. All required-AIR, transcript, commitment and opening checks
remain in place. See the [recursion patch notice](../../vendor/openvm-recursion-circuit/PATCH.md).

The small proof suite covers canonical execution, both sides of a branch, shared
code across different inputs, omitted regions, missing/wrong-height region rejection,
changed-code rejection, sparse PC slots, serialized image validation, compressed
proofs and verification with a freshly reconstructed expected baseline. Leaf circuit
constraints are also checked directly on a proof with absent preprocessed regions.

## Parameter-profile limits

The full-STF host checks the pinned App constructor's assumptions: at most 100 AIRs,
5,000 constraints per AIR, 1,000 interactions per AIR and 30,000 total trace columns.
AIR count is checked before preprocessing; the complete dimensions are checked against
key metadata before a result is accepted. The initial 141-region layout exceeded the
AIR-count assumption and is excluded from measurements. The accepted layout uses nine
regions for this STF image.

Preprocessing commits each region using the height-24 stacked PCS layout. Many small
regions therefore multiply setup work even when their logical tables are short. Larger
regions amortize this cost while retaining omission at region granularity.

## Cost and scope

Specialization moves code preprocessing into key generation. Report both key-generation
and proving time; a cheaper proving call alone does not establish a cheaper cold run.
Persistent keys can amortize setup across blocks with the same code and compiler policy.
This experiment does not remove operand execution, memory checking or interpreter work.

CPU proving is supported. Selecting fixed-code mode in the GPU inventory is explicitly
rejected. The prototype admits at most 2^24 native slots and 1,024 regions, preserving
the existing full-STF native-program ceiling. A region size must be a power of two
between 2^2 and 2^20. Fixed images are configuration data reconstructed from expected
code, not an additional witness accepted from the prover.

## Run

Run the circuit and profile-boundary tests with
`make -C benchmarks/fluent-stf specialized-tests`.

Build the usual full-ECC guests, then rebuild the General host after compiler/circuit
changes. Keep the guest artifacts unchanged for a circuit-only comparison:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo build --release --locked --manifest-path benchmarks/fluent-stf/host/Cargo.toml --bins
python3 benchmarks/fluent-stf/run-matrix.py --backends rv32 rwasm rwasm-specialized --cases fluent-block --witness-format raw --threads 8 --output artifacts/fluent-stf/fixed-code-rerun
```

The runner archives source/binary hashes, executes each mode, generates real compressed
proofs and verifies them in fresh processes. `inspect` reports the marker height,
region count and total preprocessed rows without execution or proving. These are
configuration sizes; they do not measure how many regions an execution touches.
