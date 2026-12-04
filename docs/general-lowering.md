# Native general lowering

Each canonical instruction maps to a native OpenVM block. Branches target these blocks; calls store native return PCs on an authenticated call stack; returns use RV32 JALR. A committed PC map translates compiler-produced function references into native targets. No rWasm interpreter runs inside a RISC-V guest, and no host evaluation determines guest arithmetic, control flow, fuel or memory addresses.

Six RV32 registers hold the operand-stack pointer, call-stack pointer, remaining fuel low/high words, execution budget, and initialization phase. Other registers are scratch. Operand/local values live in authenticated memory, so branch joins and loops need no host-selected register aliases. The canonical value-stack limit, including snippet headroom, and 1,024-call recursion limit produce canonical `StackOverflow` traps.

The general initializer starts at canonical PC zero with an empty operand stack. On its outermost return the backend installs public inputs and jumps to the canonical source PC. Data and element blobs are committed before execution; initialization itself writes the guest memory, globals, tables and drop flags through proved instructions. Inputs are installed once. Imports, start functions and raw rWasm inputs are rejected by the public frontend.

| Address space 2 region | Purpose |
|---|---|
| `0x000000–0x007fff` | Constant pool |
| `0x008000` | Invocation metadata |
| `0x00c000` | Memory byte length, signature latch, table lengths |
| `0x010000–0x04ffff` | Four-page guest memory |
| `0x100000` | Operand stack |
| `0x110000` | Return stack |
| `0x120000` | Global cells |
| `0x130000` | Up to 100 tables of 1,024 elements |
| `0x200000` | Canonical-to-native PC map |
| `0x300000` | Canonical data blob |
| `0x400000` | Canonical element blob |
| `0x500000` | Data-drop flags |
| `0x600000` | Element-drop flags |

Guest accesses check the whole nonwrapping range before touching memory. Bulk operations use `offset <= length` and `count <= length-offset`; zero-length endpoint accesses are valid. Copying chooses its direction inside the proof, preserving overlap semantics. Both source and destination checks precede writes. Table operations use the same range discipline in element units. Memory growth exposes previously inaccessible zero bytes; the memory never shrinks. Table growth explicitly initializes every new element.

Runtime fuel charges check the high word and low-word borrow before changing either word. Trap/success epilogues derive consumed fuel from the initial public limit and remaining fuel, then publish result/status/fuel through the authenticated public-value memory. Service-budget exhaustion uses a nonzero OpenVM termination, so it cannot create a receipt claiming an incorrect canonical trap or result.

`visited_opcodes` for this path counts emitted canonical blocks, not runtime visits. `peak_stack_slots` reports the configured canonical stack bound, not a measured input-specific high-water mark. General execution is capped at 65,536 canonical blocks; the constant pool and generated branch offsets are separately bounded. Oversized jobs return errors. This is an unaudited research backend; these tests do not establish formal equivalence or production resource safety.
