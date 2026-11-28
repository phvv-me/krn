## [ ] Benchmark protocol {#benchmarks}
Gate: Correctness contract and working timer; deep counters are not required for initial timing.

### [ ] Register the workload {#bench-workload}
Refs: 35, 37, 38

### [ ] Comparison lanes {#bench-lanes .contract}
Depends: #bench-workload
Refs: 189, 190, 411, 410, 414

### [ ] Equivalent work {#bench-semantic-admission .verify}
Depends: #bench-workload #bench-lanes
Refs: 194, 193

### [ ] Separate the clocks {#bench-clocks}
Refs: 35

#### [ ] Async timing {#bench-sync}
Refs: 35, 190, 193, 194, 195, 191

#### [ ] Warmup {#bench-warm}
Refs: 35, 192, 194

#### [ ] Clean build {#bench-build-clean}
Depends: #bench-workload
Refs: 35, 189, 190

#### [ ] First result {#bench-first-result}
Depends: #bench-workload
Refs: 35, 194, 192

#### [ ] Incremental build {#bench-build-incremental}
Depends: #bench-competitor-cache
Refs: 35, 189

#### [ ] Queued throughput {#bench-throughput}
Depends: #bench-semantic-admission #bench-sync #bench-warm
Refs: 35, 193, 190

#### [ ] Paired trials {#bench-pairs}
Depends: #bench-sync #bench-warm #bench-qualified-envelope
Refs: 35, 191, 190, 194

#### [ ] Timing evidence {#bench-distributions}
Depends: #bench-pairs
Refs: 35, 191, 192

#### [ ] Memory reuse {#bench-memory-regimes}
Depends: #bench-workload
Refs: 35

#### [ ] Fair baseline {#bench-fair}
Refs: 35

#### [ ] The krn CPU line {#bench-krn-cpu-line}
Depends: #bench-fair

#### [~] First call and import time {#bench-first-call}
Depends: #bench-fair

#### [~] Scaling ladder {#bench-scaling}
Depends: #bench-first-call

#### [~] Short krn calls run slow after an idle gap {#bench-idle-clock}
Depends: #bench-scaling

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

#### [ ] Library costs {#bench-vendor-costs}
Depends: #bench-semantic-admission #bench-fair
Refs: 35

#### [ ] Source size {#bench-source-size .contract}
Depends: #bench-lanes
Refs: 35, 373, 355, 382

#### [ ] Build footprint {#bench-artifact-size}
Depends: #bench-build-clean #bench-first-result
Refs: 35, 196

#### [ ] Maintenance trial {#bench-maintenance .research}
Depends: #bench-semantic-admission #bench-source-size
Refs: 35

### [ ] Regression decisions {#bench-gates}

Use a predeclared material slowdown threshold and uncertainty. A noisy result is inconclusive; diagnose or rerun within a budget, never retry until green.

#### [ ] Shape families {#bench-families}
Depends: #bench-pairs #bench-fair
Refs: 35, 37, 38

#### [ ] Historical comparisons {#bench-history}
Depends: #bench-pairs #bench-fair
Refs: 35, 37, 38

#### [ ] Durable results {#bench-storage}
Depends: #bench-pairs #bench-fair
Refs: 35, 37, 38

### [ ] Continuous optimization loop {#bench-iterate}

Profile → choose a cause → change lowering/schedule → correctness gate → paired measurement → integrate or reject.

#### [ ] Bound tuning {#bench-tuning}
Refs: 35, 37, 38, 422, 421, 423

#### [ ] Cache identity {#bench-cache}
Refs: 35, 37, 38

#### [ ] Competitor caches {#bench-competitor-cache}
Depends: #bench-cache
Refs: 189, 410, 411, 414

#### [ ] Measurement adapters {#bench-adapters}
Depends: #quality-export #bench-workload #bench-sync
Refs: 192, 190, 193, 194, 195, 191

#### [ ] Three kernel pilot {#bench-pilot .verify}
Depends: #bench-semantic-admission #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-adapters
Refs: 35, 37, 38

#### [ ] Small-model usability {#bench-agent}
Refs: 35, 37, 38

### [ ] Alternative baseline {#mod-baseline-trial .verify}
Refs: 183, 179, 182

#### [ ] Trial contract {#mod-baseline-scope .contract}
Depends: #bench-workload
Refs: 183, 179, 182

#### [ ] Cold compilation {#mod-baseline-cold .verify}
Depends: #bench-semantic-admission #bench-first-result #mod-baseline-scope
Refs: 183, 179, 182

#### [ ] Cached startup {#mod-baseline-replay .verify}
Depends: #bench-semantic-admission #bench-build-incremental #mod-baseline-scope
Refs: 183, 179, 182

#### [ ] Steady execution {#mod-baseline-steady .verify}
Depends: #bench-semantic-admission #bench-pairs #bench-distributions #mod-baseline-scope
Refs: 183, 179, 182

### [ ] Test the advantage {#bench-moat .research}
Refs: 248, 249, 184, 247, 183, 179

### [ ] Installation footprint {#bench-install-footprint}
Refs: 250, 203, 251

### [ ] Reference source licenses {#bench-license-boundary}
Refs: 248, 249, 184, 247, 183, 179

### [ ] Candidate roles {#bench-backend-roles .research}
Depends: #architecture-route-inventory #bench-pilot
Refs: 409, 410, 411, 416, 414

### [ ] Boundary cases {#bench-backend-features}
Depends: #backend-admission #bench-pilot
Refs: 413, 411, 410, 418

### [ ] Startup breakdown {#bench-backend-startup}
Depends: #backend-route-identity #bench-sync #bench-warm #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-fair #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-maintenance
Refs: 415, 411, 410, 414

### [ ] Tuning budgets {#bench-backend-tuning}
Depends: #bench-workload #bench-lanes
Refs: 414, 411, 421, 431

### [ ] Mixed compiler pipeline {#bench-backend-handoff}
Depends: #backend-scope-snapshot #backend-buffer-bridge #bench-sync
Refs: 40, 410, 411

### [ ] Maintenance trial {#bench-backend-maintenance}
Depends: #backend-tooling-contract #bench-backend-features
Refs: 413, 412, 418, 414

### [ ] Admission decision {#bench-backend-decision}
Depends: #bench-backend-roles #bench-backend-startup #bench-backend-tuning #bench-backend-maintenance
Refs: 409, 411, 414

### [ ] KernelBench references {#bench-kernelbench}
Depends: #bench-harness #bench-semantic-admission
Refs: kernelbench.md
