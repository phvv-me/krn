# Control and inspection

| Author chooses | Compiler owns | Test |
|---|---|---|
| Math, `items`, `by` and `then` | Shape, layout, vector width and launch | Example 293 and unseen softmax callbacks |
| Tiles, reductions, pipelined loops | Legal staging, buffer count, barriers and tail masks | Long rows in 520, streamed attention in 655 |
| Explicit lanes, storage, synchronization | Validate resources, ownership and uniformity | Honor forced placement or explain refusal |
| Vendor instruction | Validate feature and target, emit as written | NVFP4 in 657 on Thor and RTX 5080, refusal on M4 |

## T2 design

1. Type IL tiles, valid regions, owners, effects, address spaces and async dependencies.
   Verify boundaries.
2. Freeze the plan before lowering. Record source, capabilities, alternatives, layout,
   placement, stages, resources, precision and rejection reasons. Check capabilities
   across generations.
3. Verify lifetimes, bounds, synchronization and legality. Lower directly to NVVM,
   AIR or target dialects with static rules. Never benchmark during compilation. C++, Mojo, Triton, Numba and
   Rust printed from the same plans [run no faster](../docs/studies/compile-targets/README.md).
4. Link preflight capabilities, explained plans and executed routes by operation and plan
   IDs. Include cache and replay provenance. Test predicted vs actual choices,
   including fallback and graph capture. No trace allocation on hot calls.
5. Version one plan for tests, receipts and site. Keep printers replaceable and mutable IL private.
6. Derive plans from types. Compare a shared plan via MLIR.

[MX](../docs/syrk.md#reusing-scaled-rows) stripes, fused/reusable FP4/8, loss bands. NVFP4 waves and stores.
FP32 vote SM86/89/120a. R9700 LDS. Pipeline scales.

## Levels

Owner, December 23: "I also don't want to build something that is more complicated or clunky than tlx or cute
already. I want something that is general and can work for any device easily, with flexible complexity and possible
levels of performance."

Each [level](../README.md#choosing-a-level) is judged by its tokens and by its share of the best speed on every device.
Library code is general, cut by [the price of a launch](../docs/guide.md#schedules-from-a-devices-numbers), or waits to be
deleted. Card names only leave: sparse products hold 60, attention 45, SYRK 19.

1. **Tiles through the copy engine.** The tile product keeps 80 to 94% of the call's speed on Apple, and on Thor 7% in f16
   and 42% in f32. There its threads carry each tile through shared memory. Stage tiles with TMA from
   Hopper on (Triton's plain tile kernel reaches 45 to 48 TFLOP/s on Thor, ours 8), and price tile and warps. First the
   sums in tensor memory: 1,000² takes 364 us, Triton's 155. A bulk copy takes five calls, Triton's one.
2. **Products written as formulas.** `sum(a[i, k] * b[k, j] for k in range(n))` and `a[i] @ b[:, j]` reach 0.5 to 13% of the call's speed.
   Recognize them and run the tile.
3. **Natural forms.** [`krn-contact`](approach.md#how-we-know-whether-it-gets-better) runs 98% of the programs that krn was
   repaired for and 86% of those it had not met. Refused by name there: `x[mask].mean()`, `a, b = points[i]`, a gather of
   rows in a loop, `a.dot(b)` of rows, `zip`, `sorted`, `.astype`, a fold of a fold as `(x.cumsum(1) > y).sum(1)`, a sum
   of a tile over both axes, and a row too long for the shared memory of a block that is stored and read again. Known
   to be wrong without a word: `x[m - 1 - i]` or `out[i % m]` where the length `m` of another array is shorter than the
   loop, two stores of one pass where memory gives one of the places, and a window that swaps names with another before
   its array changes.
4. **Fewer tokens than TLX and CuTe.** CuTe takes 3.6× krn's tokens on 5 shared problems, Triton 2.7× on 50.
5. **Row lengths as a class.** `x.sum(1)` and every kernel that folds `x[i]` whole compile again for each new length,
   53 to 133 ms a call where other forms take 0.3 to 2.4. Capture a row at its length rounded up and check its end
   (half built: `evidence/heuristics-1224/row-lengths`). Encode a kept launch again with the new extents.
6. **One rule a question.** Each [fact](../docs/guide.md#kernels-from-a-devices-features) was timed on and off on seven
   GPUs, and [rows, columns and loops](../docs/guide.md#rows-of-a-loop) are placed by rules that read a device's own
   numbers. Left: short rows that a group folds lose up to 2.9× on the R9700, and the M5 Ultra has not run the rules of
   December 25. Folds that make fewer values than a group has lanes need a price. The means of 1,000 rows of 1,000 × 8
   take an RTX 5080 25 us where 8 are possible. A thread for each value is 2 to 3× faster than groups there, where each
   row reads its own memory, and 1.3 to 1.6× slower in attention, whose rows all read one matrix from the cache.
7. **[Loops as written](../docs/guide.md#loops-over-rows).** A sum, a search, a running total or a product spelled as loops
   runs as the method does. [One loop statement](approach.md#what-we-do-in-this-order) comes next. Left until then:
   searches with `break`, small loops around a long one, and a kernel that captures again for each new row length.

## Kernel form

Owner, December 19. A kernel is a typed function: the compiler enforces the type
of every argument and of the result. Outputs and accumulators are arguments
(`out = zeros(...)`) returned at the end. A written conversion the compiler can
solve is an error. No ignores; only `TODO` and `FIXME` comments.
[State](../docs/kernel-form.md): ruff, pyrefly and ty report no error, with no ignore left.

1. Built: index, count, extent and store conversions are capture errors.
   Next: any whose removal keeps the device code.
2. Built: number sets, union aliases, `Kernel[..., R]`, `list[E]`, `yield from`;
   an untyped signature warns. A struct may hold structs. Next: refuse it.
3. `out` parameters filled by `zeros`, held in registers where a lane owns them.
   Library first: `spmm(out=)` leaves the repeat path and traces no decision,
   `matmul` refuses a sparse left operand, `attn` takes no output.
4. One tile product, `total += tile @ b[rows, columns]`, lowered to the staged,
   ahead and direct forms by the schedule. Triton's 12 lines sit within 5% of our 150.
5. Proposed: torch tensors as arguments and results by protocol; drop host arrays.
6. Gaps: `and`/`or` read a right load early; `is None` unread; import cycles.

## Working surface

[Schedule IDs](../docs/guide.md#following-a-schedule) join plans, traces, spans
and receipts. `Trace.children()`, `diff(by_call=True)`, `Watch.within`,
`Profile.for_call`, layout `storage_parameters()`.
[Recorder](../docs/guide.md#inspecting-a-live-worker) bounds attach history.
[Watch.compiler](../docs/guide.md#watch-a-compiler-choice) shows guards, NV offsets and casts.
`Warn` checks CUDA registers/occupancy and Metal threads.
`Watch.slower_than` filters host/build times. `Watch.constraint` checks bounds.

[Invocations](../docs/guide.md#separating-repeated-executions) isolate calls,
replays and builds. `executions()` and `Watch.under` track nested work.
`Trace.work` joins profiles. [Execution.resources](../docs/guide.md#checking-launch-resources)
checks direct launches. cuBLASLt 14/14. Test graphs and other libraries.
[Watch.caller](../docs/guide.md#following-calls-through-helpers) tracks layers and partials. [Trace.method](../docs/guide.md#watching-one-instance-of-a-shared-method)
labels instances. Struct methods keep receivers across explain, capture
and rebind. Callbacks compose via nested `partial` and forward `*args`.
