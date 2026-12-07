# Native general lowering

Each canonical instruction maps to a native OpenVM block. Branches target these blocks; calls store native return PCs on an authenticated call stack; returns use RV32 JALR. A committed PC map translates compiler-produced function references into native targets. No rWasm interpreter runs inside a RISC-V guest, and no host evaluation determines guest arithmetic, control flow, fuel or memory addresses.

Six RV32 registers hold the operand-stack pointer, call-stack pointer, remaining fuel low/high words, execution budget, and initialization phase. Other registers are scratch. Operand/local values live in authenticated memory, so branch joins and loops need no host-selected register aliases. The canonical value-stack limit, including snippet headroom, and 1,024-call recursion limit produce canonical `StackOverflow` traps.

The general initializer starts at canonical PC zero with an empty operand stack. On its outermost return the backend installs public inputs and jumps to the canonical source PC. Data and element blobs are committed before execution; initialization itself writes the guest memory, globals, tables and drop flags through proved instructions. Inputs are installed once. The pure frontend rejects imports; a separate [Fluentbase profile](fluentbase-imports.md) links a typed allowlist. Start functions and raw rWasm inputs remain rejected.

| Main-memory region | Allocation |
|---|---|
| `0x008000` | Invocation metadata, including limits |
| `0x00c000` | Memory length, signature latch, table lengths |
| `0x010000` | Full configured guest capacity, up to 64 MiB |
| After guest capacity | Operand stack, then return stack |
| Next | Actual global slots and declared tables |
| Next | Canonical PC map (`4 × compiled opcode count`) |
| Next | Actual data bytes, then expanded u32 element cells |
| Next | Data/element drop flags sized from canonical indices |
| Fluentbase profile only | Input, return data, bounded output, output length/exit code, crypto scratch |

All private regions are four-byte aligned and allocated using checked arithmetic. The complete layout must fit OpenVM's 29-bit main address space. Reserving the entire guest capacity prevents future growth from reaching private state. Expanded elements have their own measured allocation, so compact Wasm encodings cannot overrun a fixed element window. Constants are encoded as native immediates/LUI and require no constant-pool allocation.

Guest accesses check the whole nonwrapping range before touching memory. Bulk operations use `offset <= length` and `count <= length-offset`; zero-length endpoint accesses are valid. Copying chooses its direction inside the proof, preserving overlap semantics. Both source and destination checks precede writes. Table operations use the same range discipline in element units. Memory growth exposes previously inaccessible zero bytes; the memory never shrinks. Table growth explicitly initializes every new element.

Runtime fuel charges check the high word and low-word borrow before changing either word. Trap/success epilogues derive consumed fuel from the initial public limit and remaining fuel, then publish result/status/fuel through the authenticated public-value memory. Service-budget exhaustion uses a nonzero OpenVM termination, so it cannot create a receipt claiming an incorrect canonical trap or result.

`visited_opcodes` for this path counts emitted canonical blocks, not runtime visits. `peak_stack_slots` reports the configured canonical stack bound, not a measured input-specific high-water mark. General execution defaults to 1,048,576 canonical blocks. Canonical code is capped at 65,536 opcodes and native code at 1,048,576 instructions. Resource profiles can select smaller bounds, and their values are authenticated. Branch offsets support the resulting native program size and must remain unambiguous in the field and within the native PC range. Oversized jobs return errors. This is an unaudited research backend; these tests do not establish formal equivalence or production resource safety.
