## [~] Examples {#examples-2}

### [~] Integer histogram {#example-2-1}
Depends: #atomic-cuda #atomic-metal #atomic-cpu #example-case-contract
Refs: 61, 32, 26, 9, 253

Build an exact histogram with capability-checked atomics and compare to a Python count reference.

**Cases.** colliding bins, empty input, tail lengths, i32/i64 where supported; reject unavailable scope/order/alignment.

- Input: bins=4; values=\[0,2,2,3].
- Expected: counts=\[1,0,2,1]; out-of-range bin follows the declared bounds error.

**Guide.** Publish a self-contained planned guide at [guides/primitives/#example-1](https://krn.dev/guides/primitives/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

Triage, 2026-11-12: partly built. Missing: empty input; out-of-range bin error; scope, order and alignment refusals; CPU leg.

### [~] Group scan {#example-2-2}
Depends: #group-cuda #group-metal #group-cpu #example-case-contract
Refs: 61, 32, 26, 9, 253

Implement inclusive scan and stable compaction with subgroup and workgroup collectives.

**Cases.** non-power-of-two group sizes, partial final group, all/none selected; no assumption of 32-wide waves.

- Input: values=\[3,1,4,1].
- Expected: inclusive=\[3,4,8,9], exclusive=\[0,3,4,8]; state the collective scope.

**Guide.** Publish a self-contained planned guide at [guides/primitives/#example-2](https://krn.dev/guides/primitives/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

### [~] Shared transpose {#example-2-3}
Depends: #memory-shared-life #memory-layout-cases #layout-ir-abi #layout-cpu #layout-cuda #layout-metal #example-case-contract
Refs: 61, 32, 26, 9, 253

Implement a tiled transpose through shared memory with uniform barriers and explicit bounds.

**Cases.** rectangular and ragged dimensions, aligned/strided layouts, resource limits; static divergent-barrier example must fail before launch. Record physical layout metadata and distinguish logical strides from shared-memory swizzles.

- Input: A=\[\[0,1,2],\[3,4,5]].
- Expected: transpose=\[\[0,3],\[1,4],\[2,5]] with ragged edge guards.

**Guide.** Publish a self-contained planned guide at [guides/primitives/#example-3](https://krn.dev/guides/primitives/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

### [~] Portable reproducible sum {#example-portable-sum}
Depends: #example-1-4 #reduce-canonical
Refs: 7, 8, 9, 253

Extend `15_reproducible_sum.py` (#example-1-4) with its admitted portable run: the same cancellation-heavy reduction under a portable requirement gives bit-identical results on the CPU backend, the Apple GPU backend (Mojo) and CUDA, because the canonical tree of #reduce-canonical fixes the order of every addition. Split from #example-1-4 by the manager on 2026-11-06, since an M1 example cannot wait on an M4 primitive.

**Cases.** the portable run on every available target agrees bit for bit with the emulator; a change of launch geometry keeps the bits; a target that cannot honor the canonical order refuses with the explained error, naming the target.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): a portable f32 sum targets NVIDIA and the CPU backend when built; Apple is refused by name.

State, 2026-11-13: example 215 requests the portable sum and shows its refusals; 452 repeats the claim. Open: the cross-backend run on a card.

