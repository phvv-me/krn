## [ ] Tuning from first principles: prune, predict, measure, remember {#tune-first-principles}
Depends: #autotuning #learned-tuning
Refs: ../05-profiling/autotuning.md, ../05-profiling/bench-examples.md, ../05-profiling/metrics.md

Owner question, 2026-11-12: why tuning is necessary and why cuBLAS does not seem to need it, whether it is pretuned for each hardware setting, whether results can be predicted from first principles, and whether a better approach exists to add to the roadmap.

### Why a kernel needs tuning
A kernel has free parameters that the algorithm does not fix: tile shape, warps per block, pipeline stages, vector width, split-K, swizzle mode, rows per block. The best values depend on the problem (extents, dtype, layouts, alignment), the hardware (SM count, shared-memory and register budgets, cache sizes, memory bandwidth against tensor-core rate) and the compiler's register allocation and scheduling. No single choice wins everywhere: on the 4090 the benchmark showed Triton's autotuner gaining 48 percent on LayerNorm and losing 8 percent on the square GEMM, and `torch.compile` beating eager by 6 times on LayerNorm while cuBLAS stayed best on GEMM.

### cuBLAS is tuned too, offline
cuBLAS and cuBLASLt ship thousands of precompiled kernels per architecture and a heuristic selector, trained and tabulated at NVIDIA from sweeps on each architecture generation (and shape family), that picks an algorithm from (architecture, SM count, dtype, layouts, M, N, K, alignment, epilogue). `cublasLtMatmulAlgoGetHeuristic` returns a ranked list, and a user may time the top few (PyTorch's TunableOp does). So it is pretuned per architecture and shape class, not per card instance, and it misses on unusual shapes. A compiler language (Triton, Helion, TileLang, krn) generates kernels from a template, so the sweep has to happen on the user's machine, at first call, unless someone ships the tables.

### Can it be predicted?
Partly. The precise time of one configuration depends on interactions no model captures exactly: cache and L2 behavior, bank conflicts, the compiler's schedule and register spills, clock and power throttling, and other kernels sharing the device (a desktop GPU running a game, a second stream, MPS). What is predictable, and cuts the space by an order of magnitude or more:
- **Hard constraints** (exact): registers and shared memory per block, occupancy, alignment and divisibility from the layout class, instruction shapes, async-copy and TMA eligibility.
- **Analytic ranking** (good to a factor): the roofline (bytes over bandwidth against FLOP over peak, the same peak table as the speed-of-light column), wave and tile quantization (how many tiles per SM, the tail effect), bytes in flight needed to cover latency (Little's law), pipeline depth against shared-memory capacity.
- **Learned priors** (good for ranking, never exact): a model over shape and hardware features trained on measured (configuration, time) rows, as AutoTVM, Ansor and the Halide autoscheduler do, and as cuBLAS's heuristic does.
Concurrent load changes which configuration is best (fewer SMs, a different occupancy target), but tuning is done in isolation, and the honest statement is that a tuned result is valid for the condition it was measured under, which the receipt records.

### The approach for krn: prune, predict, measure, remember
1. **Prune** with the exact constraints, derived from the layout class and the target facts (no candidate that cannot launch or cannot use the instruction).
2. **Predict** a ranking with the roofline and wave model, plus a learned prior over shape buckets trained on our own lake (every benchmark run is a row: target, specialization key, configuration, median, spread, bound class from the profiler).
3. **Measure** only the top few (successive halving under a bounded budget of seconds and compiles, #tune-cost-aware), with the benchmark protocol (device time, flushed L2, medians, drift) and a correctness check against the default configuration.
4. **Remember** in a persistent cache keyed by (target, SM count, driver and compiler build, specialization key with its layout class, shape bucket: extents rounded to divisibility and power-of-two classes so one result covers many calls), each entry a receipt (configuration, time, bound, conditions, date).
5. **Ship defaults** for the owned cards, the way cuBLAS ships its tables: a table exported from the lake into the package, so the first call is already good and tuning is an upgrade, never a prerequisite.
6. **Adapt online** (optional, later): a bandit over the top candidates during the first production calls, guarded by a regression check, so no explicit tuning pause is needed and a drift in conditions (a new driver, a clock change) retunes by itself.
7. **Contention-aware keys** (optional): record whether the device was shared (other processes, MPS) in the key, so a result measured alone is not applied under load without saying so.
The measured evidence for items 2 and 5 is the benchmark in `05-profiling`: the tuned-variant rows already show which problems gain from tuning, and the profile columns (bound class, achieved rate) are the features of the learned prior.
