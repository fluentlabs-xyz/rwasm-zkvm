# Native general lowering

Each canonical instruction maps to a native OpenVM block. Branches target these blocks; calls store native return PCs on an authenticated call stack; returns use RV32 JALR. A committed PC map translates compiler-produced function references into native targets. No rWasm interpreter runs inside a RISC-V guest, and no host evaluation determines guest arithmetic, control flow, fuel or memory addresses.

Seven RV32 registers hold the operand-stack pointer, the constant bounds of the operand stack, the call-stack pointer, the remaining fuel low/high words and the execution budget. Other registers hold promoted operand/local values or scratch work. A control-flow register IR retains selected values across branches and loops; private authenticated stack memory backs uncolored slots and call boundaries. Register assignments are derived from the expected program by both prover and verifier. Locals are addressed relative to the stack pointer with the load/store displacement, and constants use the immediate operand of the ALU, comparison and shift adapters where they fit. A push that can grow the stack and every pop are bounds-checked with one branch against the stack bounds, independently of the compiler's `StackCheck`. The canonical value-stack limit, including snippet headroom, and 1,024-call recursion limit produce canonical `StackOverflow` traps.

The general initializer starts at canonical PC zero with an empty operand stack, and a committed phase cell marks that it is running. On its outermost return the backend clears that cell, loads the public inputs from the committed invocation cells and jumps to the canonical source PC. Data and element blobs are committed before execution; initialization itself writes the guest memory, globals, tables and drop flags through proved instructions. A trap during this phase is published with the initialization status bit. Inputs are installed once. The pure frontend rejects imports; a separate [Fluentbase profile](../reference/syscalls.md) links a typed allowlist. Start functions and raw rWasm inputs remain rejected.

No instruction depends on the invocation. The fuel limit, the inputs and a Fluentbase frame are loaded from committed cells, and native return addresses are constants of the program, so every invocation of a module proves the same program commitment.

| Main-memory region | Allocation |
|---|---|
| `0x008000` | Statement metadata, including limits |
| `0x008800` | Invocation cells: fuel limit, saturation flag, input count, inputs, Fluentbase frame |
| `0x00c000` | Memory length, signature latch, initialization phase, table lengths |
| `0x010000` | Full configured guest capacity, up to 64 MiB |
| After guest capacity | Operand stack, then return stack |
| Next | Actual global slots and declared tables |
| Next | Canonical PC map (`4 × compiled opcode count`) |
| Next | Actual data bytes, then expanded u32 element cells |
| Next | Data/element drop flags sized from canonical indices |
| Fluentbase profile only | Input, return data and output at their full 16 MiB capacity, output length/exit code, crypto scratch |

All private regions are four-byte aligned and allocated using checked arithmetic. The complete layout must fit OpenVM's 29-bit main address space. Reserving the entire guest capacity prevents future growth from reaching private state. Expanded elements have their own measured allocation, so compact Wasm encodings cannot overrun a fixed element window. Constants are encoded as native immediates/LUI and require no constant-pool allocation.

Guest accesses check the whole nonwrapping range before touching memory. Bulk operations use `offset <= length` and `count <= length-offset`; zero-length endpoint accesses are valid. Copying chooses its direction inside the proof, preserving overlap semantics: backwards only when the source lies below an overlapping destination. When source and destination share their word alignment the bulk moves as words, sixteen bytes per iteration; otherwise four bytes per iteration. Fills replicate the byte into a word. Both source and destination checks precede writes. Table operations use the same range discipline in element units. Memory growth exposes previously inaccessible zero bytes; the memory never shrinks. Table growth explicitly initializes every new element.

Runtime fuel charges compare the charge with the low word first and touch the high word only on a borrow, so the common case is three instructions; a failed charge changes neither word. With a committed limit of `u64::MAX` the canonical store saturates instead of failing, and the proof reads that from the invocation cells. Trap/success epilogues derive consumed fuel from the committed limit and remaining fuel, then publish result/status/fuel through the authenticated public-value memory. Service-budget exhaustion uses a nonzero OpenVM termination, so it cannot create a receipt claiming an incorrect canonical trap or result.

`visited_opcodes` for this path counts emitted canonical blocks, not runtime visits. `peak_stack_slots` reports the configured canonical stack bound, not a measured input-specific high-water mark. General execution defaults to a budget of 67,108,864 canonical instructions, counted in a signed register that is decremented per instruction and checked at every control transfer and before an outcome is published. Canonical code defaults to 65,536 opcodes and native code to 1,048,576 instructions. Resource profiles can select other bounds, and their values are authenticated. Branch offsets support the resulting native program size and must remain unambiguous in the field and within the native PC range. Oversized jobs return errors. This is an unaudited research backend; these tests do not establish formal equivalence or production resource safety.

## Optimized general lowering

The general path combines a block-local alias cache with control-flow register IR, liveness and interference coloring across branches and loops. It folds stack-pointer updates, reuses proven memory facts and supports optional fuel and static initialization. See [optimization policies](optimizations.md) for eligibility, identity binding and preserved checks.
