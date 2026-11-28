## [ ] Benchmark protocol {#benchmarks}
Gate: Correctness contract and working timer; deep counters are not required for initial timing.

### [ ] Register the workload {#bench-workload}
Refs: 35, 37, 38

Freeze source and input identity, shapes, layouts, storage and arithmetic dtypes, numerical acceptance, allocation behavior, target, workspace and tuning budget before comparisons.

### [ ] Comparison lanes {#bench-lanes .contract}
Depends: #bench-workload
Refs: 189, 190, 411, 410, 414

Separate algorithm-controlled from independently tuned comparisons and upstream-native kernels from krn-adapter kernels, identifying vendor-library calls so fast upstream demonstrations never count as krn support.

### [ ] Equivalent work {#bench-semantic-admission .verify}
Depends: #bench-workload #bench-lanes
Refs: 194, 193

Reject comparisons with mismatched product precision, overflow, output allocation, layout conversion or numerical acceptance before accepting their timing.

### [ ] Separate the clocks {#bench-clocks}
Refs: 35

Report cold import/JIT, warm launch overhead, device compute, transfers and end-to-end latency separately.

#### [ ] Async timing {#bench-sync}
Refs: 35, 190, 193, 194, 195, 191

Use appropriate stream/device completion and device timestamps; exclude setup only when both candidate and baseline exclude it. Test the timing harness on a known sequence.

#### [ ] Warmup {#bench-warm}
Refs: 35, 192, 194

Initialize runtime/compiler caches explicitly; establish a stable run state rather than choosing the best-looking warmup count.

Decided (owner, 2026-11-24: "Fixed counts, but half warmups and batches. Timeout needs to be lower too. Our kernel can't be compiling for over 10s I think and execution can't take more than 3s in general for every example"). `kbench.protocol.Protocol` now runs the same counts for every version, with no stop rule on a series' spread:
- warm-up: 25 calls back to back, and on for at least 0.25 s so a short call still brings the clocks up;
- steady series: 50 batches, each of K calls sized from the warm call to last about 1 ms (at most 1000 calls);
- settle: 20 calls, each cooled and flushed;
- latency series: 30 isolated calls, each after a flush.

Bounds, each enforced by the bench plugin with a watchdog 30 s past it that records `timeout` and ends a process stuck in native code (an MPS cumsum that never completed, M4 Pro, 2026-11-23):
- the body of a version (inputs placed, the first call with any compile, the check): 10 s (`compile_seconds`);
- the timed series together: 3 s (`run_seconds`), so a call of more than about 22 ms times out;
- an item's setup and teardown (inputs and reference made and freed): the campaign's `test_timeout`, 120 s.

A campaign's unrecorded first round lifts the compile bound (`prime_compile_seconds`, 1800 s) so caches and autotuners fill once; every recorded round runs under 10 s. First check, RTX 4090 softmax: every competitor passes; krn's plain `_krn.py` takes 196 us a call at small (krn_library 19, torch 3) and times out at mid.

#### [ ] Clean build {#bench-build-clean}
Depends: #bench-workload
Refs: 35, 189, 190

Measure clean compilation of cuda-python backend kernels (NVVM IR text through libNVVM to cubin), Mojo kernels and, once it exists, llvmlite CPU kernels separately from installation and downloads while retaining the toolchain versions and output artifact identity.

#### [ ] First result {#bench-first-result}
Depends: #bench-workload
Refs: 35, 194, 192

Measure a fresh process with an isolated JIT artifact cache through its first completed result and separately attribute import, context setup and compilation where supported.

#### [ ] Incremental build {#bench-build-incremental}
Depends: #bench-competitor-cache
Refs: 35, 189

Measure warm artifact reuse, one source edit and a new shape or dtype specialization without describing retained driver or OS caches as fully cold.

#### [ ] Queued throughput {#bench-throughput}
Depends: #bench-semantic-admission #bench-sync #bench-warm
Refs: 35, 193, 190

Measure bounded queued throughput separately from host enqueue overhead, synchronized latency and device event duration using a declared queue depth.

#### [ ] Paired trials {#bench-pairs}
Depends: #bench-sync #bench-warm #bench-qualified-envelope
Refs: 35, 191, 190, 194

Alternate or randomize candidate/baseline order on an otherwise idle device. Keep raw samples, noise/uncertainty and relevant power/thermal state.

#### [ ] Timing evidence {#bench-distributions}
Depends: #bench-pairs
Refs: 35, 191, 192

Retain raw paired samples and process replicates with a bounded noise policy, per-case uncertainty and all failures instead of reporting only favorable averages.

#### [ ] Memory reuse {#bench-memory-regimes}
Depends: #bench-workload
Refs: 35

Name cache-hot and streaming-memory regimes explicitly and match input reuse or report the difference without silently warming only one candidate.

#### [ ] Fair baseline {#bench-fair}
Refs: 35

Match accuracy, layout, batch, workspace and tuning costs. Vendor dispatch is an integration result; distinguish it from generated-kernel performance.

#### [ ] The krn CPU line {#bench-krn-cpu-line}
Depends: #bench-fair

**Do.** The kernelbench session makes one item per device of `krn.devices()`, but it has one host for the whole session (the default device's) and each language has one expected placement, a GPU for krn. On the Mac, 2026-11-14, the `neon` items at the small size gave 115 rows failed and 23 correct: 110 failed with "ran on cpu, expected gpu", which is kbench's own placement check and not a wrong value, and 5 with a PlacementError because their setup made its tensors on the default device (those five setups now pass `device=`). The same rows on `apple_m4` gave 140 correct, 9 named refusals, 3 skipped and none failed. Give each placed item the host of its own device (its timer, its flush, its machine facts and its expected placement), in kbench and in `examples/kernelbench/conftest.py`, so a CPU row is timed by the CPU clock and reported under the CPU line. Run the two devices in separate sessions: the kb sizes on the CPU take hours (a session of every krn row on both devices reached 15 percent in 45 minutes). **Check.** A `neon` session of the small sizes has no "expected gpu" row, the records name the CPU as the device of those rows, and the headline's CPU table has a krn row.

#### [~] First call and import time {#bench-first-call}
Depends: #bench-fair

**Do.** Owner, 2026-11-14: track the first call of every example, to see what compiling costs. Three numbers, each on the host clock with the device synchronized: the import of the language, the first call of a version in a fresh process, and the steady call. **Built 2026-11-14.** Every kbench row carries `first_call_ns` (the call the body benched, synchronized before and after) and `first_call_cold` (true for the first test of that version file in the session, whose call compiles). On the M4 Pro a cold krn first call took 36 to 204 ms over ten rows, and a warm first call at a new size 8 to 39 ms more than its median. `import krn` took 1970 ms against 480 ms for `import torch`: every operation asked for its source closure when it was declared, and each request walked the whole syntax tree of its file (710 walks). The absolute imports of a file are now found once (`Module.absolute_imports`), and the import takes 480 ms. **Open.** The report does not read the two fields yet; the import time and a first call in a fresh process per version are measured by a script, not by kbench; the first call is one number, not yet split into capture, printing, assembly, pipeline creation and launch; the same numbers on the cards. **Check.** The headline shows, per language, import, cold first call and steady call side by side, and a cold first call is never read from a row whose `first_call_cold` is false.

#### [~] Scaling ladder {#bench-scaling}
Depends: #bench-first-call

**Do.** Owner, 2026-11-14: measure how each metric scales, as the alpha and beta of a linear model; and, the same day, approved: the headline scaling numbers are the floor, the asymptotic rate and the half-rate work, with the line as a secondary column. Time each version on a ladder of sizes along the example's batch axis, so the work is linear in the size, and report three numbers per version and device: the floor (the time of the smallest rung), the asymptotic rate (the highest rate a whole call reached on any rung, a measured rate and never an extrapolated one) and the half-rate work (the work at which a whole call first reaches half of that rate, interpolated between two rungs on logarithmic axes). A line `ns = alpha + work / rate` is fitted on relative error, with its worst miss beside it, and is never the only number. **Built 2026-11-14.** `pytest examples/kernelbench --bench-ladder` runs, in place of small and the timed size, up to seven sizes per example: the timed class with the batch axis of the `[check]` table at extents spaced geometrically from one row to its own (`Common.ladder`). Each rung is a row of its own (`size_class` `kb-rung0` to `kb-rung6`, checked against the oracle like any size), and the session adds one row of status `scaling` per version and device (`kbench.scaling`, `records.ScalingRow`) with the three numbers over operations and over bytes, the line and `line_fits` (false above a 15 percent miss). 116 of the 140 folders have a ladder under kb; the others have no `[check]` axis, an axis shorter than five distinct extents, or work that does not grow with the axis. The report leaves rung and scaling rows out of its size tables. First session, M4 Pro GPU, nine examples in krn, torch and MLX, 175 rows all correct, 5 minutes (`tmp/bench/m4pro-20261114T042604Z-f497bc85.json`):

| Example | krn floor, rate | torch floor, rate | MLX floor, rate |
|---|---|---|---|
| L1_001 square matmul | 3.57 ms, 4.66 TFLOP/s | 0.49 ms, 5.50 TFLOP/s | 0.65 ms, 5.36 TFLOP/s |
| L1_005 matrix times scalar | 0.25 ms, 143 GB/s | 0.14 ms, 236 GB/s | no version |
| L1_019 ReLU | 0.33 ms, 140 GB/s | 0.17 ms, 231 GB/s | no version |
| L1_023 softmax | 89.7 ms, 6.6 GB/s | 0.21 ms, 119 GB/s | 0.45 ms, 152 GB/s |
| L1_026 GELU (erf) | 0.46 ms, 70 GB/s | 0.18 ms, 227 GB/s | 0.22 ms, 230 GB/s |
| L1_040 layernorm | 21.7 ms, 19.6 GB/s | 1.81 ms, 118 GB/s | 1.57 ms, 115 GB/s |
| L1_047 sum over a dimension | 1.59 ms, 212 GB/s | 0.57 ms, 227 GB/s | 0.64 ms, 203 GB/s |
| L1_088 GELU (tanh) | 0.21 ms, 123 GB/s | 0.20 ms, 27 GB/s | 0.18 ms, 95 GB/s |
| L1_089 cumsum | 3.54 ms, 79 GB/s | 0.19 ms, 230 GB/s | 0.23 ms, 233 GB/s |

The line missed a rung by more than 15 percent for 17 of the 25 versions (krn 17 to 65 percent on eight of nine, torch 7 to 38, MLX 12 to 49), which is why it is secondary. What the ladder showed on its first day: #interop-own-capsule-calls (a krn defect), #bench-idle-clock, #found-row-parallel and #found-split-k. **Open.** The report pages and benchmarks.json do not show the ladder yet (a ladder plot per example with every language, and the three numbers in the headline); the report cannot be regenerated while the lake drive is down, and the first plot was drawn by a script from the local records. Peak device memory over the same ladder. An example whose operation count is zero (GM_07 transpose) has no ladder although its bytes grow. The NVIDIA cards and the `neon` line (#bench-krn-cpu-line). The full ladder of all 116 folders has not run. L1_003 batched matmul fails its check at `mid` for krn and torch alike on the M4 Pro (max error 8e-5 against atol 1e-5), with or without the ladder: the tolerance of that size class is too tight for values near zero. **Check.** A ladder plot per example with every language on it in the generated pages, the three numbers in the records, and a line that misses by more than 15 percent marked in the row.

#### [~] Short krn calls run slow after an idle gap {#bench-idle-clock}
Depends: #bench-scaling

**Do.** Found 2026-11-14 with the first ladder, M4 Pro GPU: under the protocol krn's one-row matmul (64 tiles, k 4096) takes 3.6 ms, back to back 1.3 ms; torch's takes 0.49 ms and 0.44 ms. **Measured 2026-11-14 (evening)** with the launch split of #profile-launch-wait. The time is on the device, not in krn's host path: of the 3.6 ms, 0.13 ms is encoding, 0.3 ms the wait between submit and start, 3.05 ms device time and 0.08 ms the wake of the host; back to back the device time of the same launch is 1.03 ms, and with only the fill between calls 0.68 ms. So the GPU runs the same kernel up to 4.5 times slower after it has rested. Over the ladder the extra time of a map grows with its size up to about 0.7 ms and is gone once a call lasts about 1.4 ms (ReLU: 0.16 ms for a launch worth 0.02 ms at full speed, 0.90 ms for one worth 0.18 ms, 1.47 ms for one worth 1.41 ms), which reads as about the first millisecond after an idle running at a fifth of the speed. Metal books that time as wait in one rhythm and as device time in another (0.42 ms of wait and 0.18 ms of device time back to back; 0.06 ms and 0.84 ms inside the harness), so only their sum is read. Three launches queued without a sync between them pay it once (median wait 0.15 ms). In the profiled ladder krn's matmul pays it at four rungs and its ReLU and erf GELU at one each (median over warm time 2.3 to 2.7), MLX's matmul at one rung (2.5) and torch at none (1.0 to 1.4). Every row now carries `warm_ns` (#bench-warm-median), so the cost is in the records. **Cause read 2026-11-14 (night)** with krn's own counters (#profile-device-clock-energy), no root: the GPU sets its clock by its load. Idle it is powered off; a 25 MB map called back to back runs at 338 MHz for the whole window, the lowest of 16 clocks, and a 1.6 GB map at 1578 MHz for 98 percent of it, a ratio of 4.7 that matches the slowdown. torch is not exempt: its 25 MB ReLU also runs at 338 MHz for 98 percent of the window. It is faster there because it asks less of the GPU: 0.28 mJ a call against 1.61 mJ for krn's, and 0.60 mJ against 8.2 mJ for the one-row matmul. So the floor of a krn row is the work krn gives the GPU for each element at the lowest clock, and the fix is in the kernels (#found-map-chunks, #found-ragged-tiles, #found-row-parallel), not in the launch path. **Open.** Whether the protocol should name its rhythm (a fixed idle before a cold sample, none before a warm one) in place of the pause its temperature readings happen to leave. **Check.** An example prints one short kernel's device time back to back and after a gap (840 does), and the cause is named with a reading of the power state.

#### [~] krn's own capsule calls {#interop-own-capsule-calls}
**Do.** Found 2026-11-14 by the first ladder session: `krn.tensor(numpy_array)` raised "PyCapsule is not an untaken DLPack tensor" for every krn row of a session that also collects a warp version. krn set argument types on `ctypes.pythonapi.PyCapsule_IsValid` and its siblings and passed a capsule by address; an attribute of `ctypes.pythonapi` is one function object the whole process shares, and `import warp` sets other argument types on it. **Built 2026-11-14.** `krn.runtime.interop` and `krn._internals.cuda.dlpack` take each call by item (`ctypes.pythonapi["PyCapsule_IsValid"]`), which makes a function object of krn's own. After the change a process that imports krn, torch, MLX, jax, warp, tilelang, numba and juliacall builds a tensor from a NumPy array, the ladder session passes, and the ten interop, export, bench and profile files of `tests/integration` pass on both Mac devices (52 cases). **Open.** An example that imports warp beside krn; the NVIDIA side of `cuda/dlpack.py` has not run. **Check.** That example passes on every device.

#### [~] Threadgroup memory in the Apple kernel record {#profile-apple-threadgroup-memory}
**Do.** A threadgroup that reserves more threadgroup memory runs slower on the Apple GPU (#found-direct-store), so a profile must show it. **Built 2026-11-14.** A profiled Metal launch records the `staticThreadgroupMemoryLength` of its pipeline as the kernel's static shared memory (9216 bytes for the 64 by 64 GEMM). **Open.** Registers per thread have no Metal counterpart; the same field in `explain()` before a launch. **Check.** An example prints the field for two tilings of one kernel.

#### [~] The wait and the threads of a launch {#profile-launch-wait}
**Do.** A profile must say where the time of a launch went and how the launch was shaped, without root. **Built 2026-11-14.** A kernel record carries the host time of its submit (`submitted_ns`, read at the commit of its Metal command buffer), `wait_ns` (submit to first instruction on the device) and `threads` (grid blocks times threads per block). `Profile.efficiency()` shows per kernel the shortest call (`best_ms`), the median wait and the shared memory of a block, so a kernel whose total is far above calls times best is one the device ran slow at times. Example 840 prints the split and passes on `apple_m4` and `neon` (the CPU records no kernel and says so). Limits found the same day: a launch queued behind another has the wait of its predecessor booked as its own device time (a 0.18 ms map behind an 11 ms one reads 11.3 ms), and Metal moves the first millisecond after an idle between wait and device time, so the sum is the robust figure. **Open.** The submit time on CUDA (CUPTI has a queued and a submitted stamp); the same fields in `explain()` before a launch; a note in the report when launches overlap. **Check.** The example on a card prints a wait.

#### [~] The clock and the energy of a run {#profile-device-clock-energy}
**Do.** Owner, 2026-11-14 (night): read the power state inside krn, with no `powermetrics` and no root. **Built 2026-11-14.** `device.readings(during=work)` runs `work` between two readings of the device's counters and returns `energy_j`, `power_w`, `clock_mhz` (the mean clock while the device was on), `max_clock_mhz` and `clock_residency` (the share of the window at each clock, 0 MHz being powered off) of exactly that work; `readings(interval=...)` reads the same over a wait. On Apple the counters are IOReport's `GPU Energy` and the residency of the GPU's performance states, whose clocks are the `voltage-states9` table of the power manager node (16 states, 0 to 1578 MHz on the M4 Pro), read through ctypes (`krn.hw.apple`), which needs no privilege and no new dependency; the earlier one-off power reader is replaced by it. A device with no such counter raises the named `TargetError`. kbench meters every row through the device's guard, for every language on the device: `warm_energy_j` (the energy of one warm call), `warm_clock_mhz` and `clock_mhz`. Example 842 passes on `apple_m4` and `neon`. Metered ladder, M4 Pro, nine examples (`tmp/bench/m4pro-20261114T091154Z-397761b6.json`), energy of a warm call, krn over torch, at the smallest and the largest rung: scalar product 2.5 and 2.7 (10.9 at 213 MB), ReLU 2.6 and 3.5, erf GELU 4.0 and 6.3 (18.3 at 72 MB), softmax 1488 and 5.2, layernorm 12.8 and 5.2, cumsum 87.7 and 2.8, sum over a dimension 15.6 and 1.6, square matmul 11.9 and 1.2, tanh GELU 1.0 and 0.3. Energy separates the versions where time does not: at the top rung the scalar product is 1.6 times torch's time and 2.7 times its energy at the same clock. **Slices, 2026-11-14 (late).** Owner: use a second thread, which the free-threaded build runs beside the work. `readings(during=work, every=seconds)` starts a thread that reads the counters at that period while `work` runs, and `slices` is the run cut at those readings, each with its own interval, energy and clocks. It passes on the GIL build and on `krn-ft` with the GIL off (example 842 on both). What limits it is the counter, not the interpreter: one IOReport sample takes 3.5 ms in the kernel, so a slice is 5 ms at the shortest on either build, and the energy channel moves about every 10 ms. A trace of a 1.6 GB map started from idle shows the governor climbing 338, 618, 796, 1056, 1182, 1380, 1578 MHz over about 65 ms, a step about every 10 ms: work shorter than that never runs at the top clock, which is the kink of the ladder (#bench-idle-clock; the 'first millisecond' written there earlier was a guess, and this is the measurement). **Open.** A cheaper sample from a subscription to the two channels alone; the cards (NVML has an energy counter and a clock reading); the CPU's energy channels; the report's columns, which need the lake; one architecture finding of the rules gate on the new `krn.hw.apple` package (its instability metric against `krn.hw.devices`). **Check.** Example 842 on a card prints an energy and a clock, and the headline shows energy per call beside time.

#### [~] Hot and cold latency {#profile-latency}
**Do.** One timing of a short kernel says little on a device that clocks down (#bench-idle-clock). **Built 2026-11-14.** `krn.profile.latency(fn, sync=..., gap=0.02)` times a call back to back and after an idle gap and returns both series and `idle_penalty`, the cold median over the hot one. On the M4 Pro a 2^20 element map takes 0.41 ms hot and 0.73 ms cold (1.79), and 0.74 ms and 0.84 ms on the CPU (1.13). **Open.** The cards. **Check.** Example 840 on every device.

#### [~] The warm median of a benchmark row {#bench-warm-median}
**Do.** The protocol flushes and pauses before each sample, which a short kernel pays several times over on a GPU that clocks down. **Built 2026-11-14.** Every row carries `warm_ns`, the median of the last warmup window (calls back to back, no flush), at no extra cost: `median_ns` over `warm_ns` is what the flush and the pause cost that version. **Open.** The report does not read it; a leaderboard column for it needs the lake. **Check.** The headline shows the warm and the protocol time of the launch-bound rows side by side.

#### [~] krn's kernel window in a benchmark row {#bench-krn-window}
**Do.** Under `--bench-profile` a krn row on the Mac had the busy time of its window and no kernel. **Built 2026-11-14.** krn's host opens krn's own profiler around the call (`KrnWindow`), so the row names its longest kernel with its device time, the threads it started (`profile_threads`), the shared memory of a block (`profile_shared_bytes`) and its wait (`profile_wait_ms`). The bytes of a row over its threads are the elements one thread walks, the serial part of the launch (#profile-work-span). First profiled ladder: `tmp/bench/m4pro-20261114T052011Z-f619f8db.json`. **Open.** The same three fields on the cards through CUPTI; the report's query lists its columns by name and does not read them yet. **Check.** A card row carries the three fields.

#### [~] Work and span of a launch {#profile-work-span}
Depends: #bench-krn-window

**Do.** The profiled ladder of 2026-11-14 reads as one rule on the M4 Pro GPU: the device time of a launch is the larger of its span times the latency of one serial step, and its work over the device's rate. A serial step that reads memory costs about 100 ns there, a hundred times a CPU's, since a GPU thread waits for each load in turn: softmax walks 393216 elements twice in one thread and takes 85.6 ms (109 ns a step), cumsum 32768 elements in 3.13 ms (95 ns), layernorm 32768 elements three times per thread in 21.0 ms (213 ns), and the sum over a dimension 2048 strided loads in 1.26 ms (615 ns). At the other end a map with one thread per element (span 1) tops out at 143 GB/s where torch reaches 236 GB/s: the thread itself is the cost. The compiler knows the trip count of every loop inside a thread once the shapes are bound, so `explain()` and the profile should state, per launch, the work (element steps), the width (threads) and the span (the longest chain of steps one thread runs), and after a run the measured time per step and which of the two bounds held. **Built 2026-11-14 (night), first cut.** `explain()` reports the width and the depth of a launch before it runs: `threads` (the grid times the threads of a block) and `passes`, the loop passes one thread runs in sequence (`krn.compiler.depth`: loops in a row add, nested loops multiply, the items of an `items` loop are shared by the threads, a bound that reads a dimension through a local is followed, and a loop whose trips the arguments do not give makes the count a lower bound). It prints a row for each with a verdict: a chain above 4096 passes is named as the likely bound of the launch, and one pass per thread as a launch whose threads are its cost. On the profiled kernels it reads 786432 passes for softmax, 393216 for cumsum, 2048 for the strided sum, 1152 for layernorm, 256 for the tiled product and 1 for the maps, the figures the profile measured. Example 841 passes on `apple_m4` and `neon`, and the ten integration files that call `explain()` pass on both. The word in the code is depth, since span already names a source position and a profiled region. **Open.** The work of a launch (element steps), which needs the elements a tile operation touches; a tile operation counts as one pass whatever it folds inside; the measured time per pass in the profile, and the verdict made from it and the device's rate in place of a fixed 4096; the latency of a pass per target in the facts. Owner, 2026-11-14 (night): agreed to this build order (this report, then declared reductions with softmax first, then map runs), to the protocol recording a warm and an after-idle time per row in place of the accidental pause (#bench-idle-clock), and to running `powermetrics` for the power state. **Check.** An example prints work, width and depth for a map, a row reduction and a tiled product, and the profile names the depth-bound one from a measurement.

#### [ ] Library costs {#bench-vendor-costs}
Depends: #bench-semantic-admission #bench-fair
Refs: 35

Match vendor-library precision, workspace and tuning budgets while reporting conversion, packing, transfer and initialization separately and in end-to-end cost.

#### [ ] Source size {#bench-source-size .contract}
Depends: #bench-lanes
Refs: 35, 373, 355, 382

Count formatted algorithm code, required helpers, handwritten intrinsics and host or build glue separately while identifying vendor calls and excluding generated code from handwritten counts.

- Use the translated reference corpus to report algorithm, schedule, reusable helpers and host harness separately; include generated code and dependency footprint without hiding them in a one-line library call.
- Refresh the original source revision and preserve its license before copying implementation code; an independently written API translation is a distinct artifact.

#### [ ] Build footprint {#bench-artifact-size}
Depends: #bench-build-clean #bench-first-result
Refs: 35, 196

Record compiled artifact bytes, available intermediate-code size, compiler peak memory and specialization count with shared libraries identified separately.

#### [ ] Maintenance trial {#bench-maintenance .research}
Depends: #bench-semantic-admission #bench-source-size
Refs: 35

Compare one held-out semantic edit or bug repair under fixed acceptance cases using elapsed work, attempts, regressions and review effort rather than line count alone.

### [ ] Regression decisions {#bench-gates}

Use a predeclared material slowdown threshold and uncertainty. A noisy result is inconclusive; diagnose or rerun within a budget, never retry until green.

#### [ ] Shape families {#bench-families}
Depends: #bench-pairs #bench-fair
Refs: 35, 37, 38

Include small/large, aligned/ragged, memory-bound/compute-bound and realistic distributions. Do not hide severe regressions inside one aggregate score.

#### [ ] Historical comparisons {#bench-history}
Depends: #bench-pairs #bench-fair
Refs: 35, 37, 38

Compare compatible hardware/software/policies. A driver or compiler update establishes a new baseline unless comparability is demonstrated.

#### [ ] Durable results {#bench-storage}
Depends: #bench-pairs #bench-fair
Refs: 35, 37, 38

Store samples and artifacts through Mainboard’s lake; publish a compact versioned summary with links to the evidence.

### [ ] Continuous optimization loop {#bench-iterate}

Profile → choose a cause → change lowering/schedule → correctness gate → paired measurement → integrate or reject.

#### [ ] Bound tuning {#bench-tuning}
Refs: 35, 37, 38, 422, 421, 423

Use the autotuning feature’s contract admission, shared search budget, trial ledger and stable promotion rules for all generated and vendor candidates; benchmarking a compiler never authorizes hidden nested searches.

#### [ ] Cache identity {#bench-cache}
Refs: 35, 37, 38

Include source, compiler, target, layout and numerical policy. Result memoization waits for an explicit purity/mutation/ownership contract.

#### [ ] Competitor caches {#bench-competitor-cache}
Depends: #bench-cache
Refs: 189, 410, 411, 414

Use campaign-local namespaces for frontend, compiler, autotuning and driver caches, archive binary identities and distinguish cold process, cold compilation, cached compilation and repeated launch without clearing a user cache or claiming that a new process is necessarily cold.

#### [ ] Measurement adapters {#bench-adapters}
Depends: #quality-export #bench-workload #bench-sync
Refs: 192, 190, 193, 194, 195, 191

Normalize native timers and selected framework harnesses into one result schema without making every benchmark framework a runtime dependency. Label synchronized host wall time, device-event time and queued throughput as separate measurement kinds in one validated result schema.

#### [ ] Three kernel pilot {#bench-pilot .verify}
Depends: #bench-semantic-admission #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-adapters
Refs: 35, 37, 38

Compare integer affine, cancellation-heavy row reduction and an admitted transpose on compatible owned hardware before expanding to GEMM or a broad language matrix.

#### [ ] Small-model usability {#bench-agent}
Refs: 35, 37, 38

Use held-out kernel tasks and a fixed budget. Count successful correct solutions, repair effort, total cost and readability; short code alone is insufficient.

### [ ] Alternative baseline {#mod-baseline-trial .verify}
Refs: 183, 179, 182

Compare one already admitted affine or reduction workload with a pinned Mojo or MAX baseline under matched numerical and transfer contracts on owned hardware.

#### [ ] Trial contract {#mod-baseline-scope .contract}
Depends: #bench-workload
Refs: 183, 179, 182

Select one workload, input family, backend and independent oracle from accepted examples and record exact comparator release support without requiring future math or text features.

#### [ ] Cold compilation {#mod-baseline-cold .verify}
Depends: #bench-semantic-admission #bench-first-result #mod-baseline-scope
Refs: 183, 179, 182

Run the selected Mojo or MAX comparator through the existing first-result harness and record supported phase timings and unavailable observations.

#### [ ] Cached startup {#mod-baseline-replay .verify}
Depends: #bench-semantic-admission #bench-build-incremental #mod-baseline-scope
Refs: 183, 179, 182

Run the selected comparator through the existing cached-startup harness using versioned competitor cache identities.

#### [ ] Steady execution {#mod-baseline-steady .verify}
Depends: #bench-semantic-admission #bench-pairs #bench-distributions #mod-baseline-scope
Refs: 183, 179, 182

Run the selected comparator through the existing paired-trial harness and retain correctness results, distributions and failures.

### [ ] Test the advantage {#bench-moat .research}
Refs: 248, 249, 184, 247, 183, 179

Compare ordinary Python authoring, numerical diagnostics, scientific workload breadth and repair effort against current Mojo MAX Triton TileLang and vendor libraries; keep krn only where a measured advantage justifies maintaining another compiler.

### [ ] Installation footprint {#bench-install-footprint}
Refs: 250, 203, 251

Compare minimal runtime and full developer installations separately using pinned dependency closures, downloaded bytes, installed bytes, fresh-process import, cold compile and first synchronized result; do not compare a vendor runtime image with a full SDK image.

### [ ] Reference source licenses {#bench-license-boundary}
Refs: 248, 249, 184, 247, 183, 179

Pin licenses per component and revision before source study; use open Mojo code where licensed and public MAX contracts for comparisons without feeding restricted replacement-oriented source into implementation agents.

### [ ] Candidate roles {#bench-backend-roles .research}
Depends: #architecture-route-inventory #bench-pilot
Refs: 409, 410, 411, 416, 414

Run native Mojo and TileLang references beside the current direct path on matched owned hardware, and admit Helion as a PyTorch-oriented comparison baseline only, never as a krn backend (manager, 2026-11-06).

### [ ] Boundary cases {#bench-backend-features}
Depends: #backend-admission #bench-pilot
Refs: 413, 411, 410, 418

Extend the three-kernel pilot with named callback composition, strided views, checked failure and staged matrix multiplication, recording supported, faithfully composed and refused cases separately before broad adapter qualification.

```python
# Tiny expected results for independently implemented candidates.
# affine: 2 * [0, 1, -2] + 1 == [1, 3, -3]
# callback square then plus one: [1, 2, 3] -> [2, 5, 10]
# transpose: [[0, 1, 2], [3, 4, 5]] -> [[0, 3], [1, 4], [2, 5]]
# checked division: [2, 0, 4], lane-local handler -> [0.5, -1, 0.25]
# uncaught zero: ZeroDivisionError at completion, not a silent infinity
# GEMM: [[1,2,3],[4,5,6]] @ [[1,0],[0,1],[1,1]] == [[4,5],[10,11]]
```

### [ ] Startup breakdown {#bench-backend-startup}
Depends: #backend-route-identity #bench-sync #bench-warm #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-fair #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-maintenance
Refs: 415, 411, 410, 414

Measure dependency download and installed size, clean source build, import/context creation, capture, lowering, native compilation, module load, tuning and time to the first correct result separately, recording unavailable internal timers rather than inventing a phase split.

### [ ] Tuning budgets {#bench-backend-tuning}
Depends: #bench-workload #bench-lanes
Refs: 414, 411, 421, 431

Publish default-settings startup and fixed-budget tuning as distinct comparisons with identical admission rules, explicit wall-time/trial limits and saved tuning cost, so an untuned Helion kernel is not compared with a hand-tuned alternative as a compiler quality verdict. Record candidate generation, compilation, validation, model overhead and cache warmth, allowing upstream tuners only under the same end-to-end budget.

### [ ] Mixed compiler pipeline {#bench-backend-handoff}
Depends: #backend-scope-snapshot #backend-buffer-bridge #bench-sync
Refs: 40, 410, 411

Verify affine A→square B→reduce A produces 14 from \[0,1,2] after adding one, then test nondefault streams, strided views, mutation, early reference deletion and failure cleanup while timing transfers, synchronization, peak memory and total pipeline latency.

### [ ] Maintenance trial {#bench-backend-maintenance}
Depends: #backend-tooling-contract #bench-backend-features
Refs: 413, 412, 418, 414

Have another developer change dtype, layout and a callable in each pilot and diagnose one deliberate error, recording total handwritten adapter/helper code, generated artifacts, elapsed effort, dependency conflicts and source-map quality alongside kernel code size.

### [ ] Admission decision {#bench-backend-decision}
Depends: #bench-backend-roles #bench-backend-startup #bench-backend-tuning #bench-backend-maintenance
Refs: 409, 411, 414

Choose a default only after required contract and install gates pass, adding another compiler only for a measured capability or workload benefit that outweighs install, startup and maintenance cost, with unknown and failed cases retained and no universal weighted winner.

### [ ] KernelBench references {#bench-kernelbench}
Depends: #bench-harness #bench-semantic-admission
Refs: kernelbench.md

KernelBench (ScalingIntelligence, v0.1 or later, 270 problems in four levels) is the reference suite for kernel problems, assigned to the milestone that first makes each one possible; `kernelbench.md` holds the study (73 of 270 assignable today, per-milestone table, methodology, pitfalls, first ten ports). Each ported problem is one small integration example under `examples/` that states its KernelBench id in its header, checks against a float64 reference with its own bound, and reports GB/s or TFLOP/s through the shared harness; problems a milestone blocks stay in the table until that milestone lands, then move to an example. krn ports the harness (fast_p, cold-cache timing, excessive-speedup flag, poisoned outputs, a size table per target) and never runs the CUDA-only original or copies its CUDA C++.
