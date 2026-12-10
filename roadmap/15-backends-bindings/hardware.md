## [ ] Additional hardware {#hardware}
Gate: Admission probes and capability schema exist.

### [~] AMD execution {#hw-amd}

Deferred on 2026-11-06 until we had a card; taken up on 2026-12-10 on loki's Radeon AI PRO R9700 (owner: "We should
also try to start integrating the AMD and intel GPUs, probably each needs its own agent to look into that and
specialize krn for them"). The work and its state are Lane E of #lanes-1210 (#lane-amd).

### [ ] Apple generations {#hw-apple}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)

### [ ] NVIDIA generations {#hw-nvidia}

#### [ ] Fifth-generation tensor cores on a Jetson Thor {#hw-thor}
**Do.** Owner, 2026-12-07: a Jetson Thor joins the fleet to build "the basic knowledge and tools" on the fifth
generation of tensor cores (tcgen05 and tensor memory), so kernels adapt more easily to Blackwell Ultra later. The Thor
is sm_110a (20 SMs, 128 GB of shared LPDDR5X, CUDA 13 on JetPack 7) and the only card we own with tcgen05: gold's GB10
(sm_121) and silo's 5080 (sm_120a) have none. What carries to sm_100a and sm_103a is the instruction forms (tensor
memory allocation, `tcgen05.mma`, commit, loads, descriptors) and the tools that read them; tile sizes and timings do
not, since the Thor's memory moves about 273 GB/s against a B300's 8 TB/s. **Check.** The Thor is a mainboard host,
krn has an sm_110a target, the device suite passes there, and one tcgen05 product compiles for sm_110a and sm_100a
from the same source and is correct on the Thor. **State, December 7.** The Thor is the host `thor` (CVLAB, through
the cvlab jump host in `~/.ssh/config`; `[hosts.thor]` in `mb.toml`), set up with the default and krn environments:
JetPack 7 (L4T R39.2, Ubuntu 24.04), driver 595.113 for CUDA 13.2, power mode MAXN, and the lock's CUDA 13.5 builds
run on that driver. Its GPU also drives the desktop. The vendor query (`tests/hardware/device/vendor_query.py`)
reports 20 SMs, 227 KiB of shared memory a block by opting in, 1,536 threads and 64K registers a multiprocessor,
32 MiB of L2, a 256-bit bus at 4,266 MHz (about 273 GB/s), cluster launch and memory shared coherently with the host.
krn named the card sm_110a and held no such target, so nothing compiled; `tests/hardware/thor-target.diff` adds it
(sm_100a's row, PTX 9.0, CUDA 13.0, driver 580.65.06) and renames sm_101a, which CUDA 13.0 renamed sm_110a, in the
narrow formats' message and test. The first integration suite on the Thor's GPU and Arm CPU
(`checks-1207-thor-suite.toml`, 2 h 10 min) passed 2,741, skipped 72 and failed 4 with 2 errors. Two failures were the
Thor's subnormal table, which `sm_110a` lacked: the suite measured that it keeps float32 subnormals through every op,
as the other NVIDIA cards do, so the diff now puts `sm_110a` in the measured set. Three tests whose child process runs
`python -I` imported the environment's installed krn, the unstacked tree, which could not open the Thor, and
`child-krn.diff` gives those children the parent's path; the last is `test_record_replay`'s kept receipts, whose keys
the stack changed (docs/leaderboard-bugs.md). Both fixes pass on the Thor and the M4 Pro, and `thor-target` and
`child-krn` are lines of `stack.txt`. The device tags ran (`checks-1207-thor-tags.toml`, [#hw-probe-tags](#hw-probe-tags)):
the GPU copies 221 GB/s of its 273, reaches 7.0 TFLOP/s of FMA in float32 and the half types and 0.1 in float64, 79
and 76 TFLOP/s of product in float16 and bfloat16 and 6.3 in float32, holds 232,448 bytes of shared memory a block, and
reads its 32 MiB of L2 in 149 to 166 ns and the LPDDR5X behind it in 466 to 567. `facts/peaks.py` holds no rate for
sm_110a to check those against. A tcgen05 product follows. **State, December 9.** Board 13 ran krn's part of board
10's plan on the Thor (stack through `held-readbacks`): 17,712 rows, on the GPU 3,038 correct over 177 problems, 4,294
refusals named by the target (all mxfp4, mxfp6 and nvfp4, "no verified native hardware support", although the
Thor's tensor cores are sold for FP4: open, with the tcgen05 product), 1,411 past its memory, 27 over 180 s (the
large 3D and transposed convolutions and `S3_matmul_2_4` at 10,000), 7 failed and 6 loose; its CPU 2,836 correct and 309 over
time. The failed GPU rows are the two half convolutions that fail on every NVIDIA card (`L1_056` float16 and `L1_058`
bfloat16 at batch 100, which wait on the owner's half convolution decision) and `M1_async_copy_pipeline` at a million
rows, whose 125,000 blocks along y the Thor refuses as every NVIDIA card would (65,535 at most); the GH200's boards 18
and 19 run that cell correct on the later stack, so the Thor needs its board again on the current stack. No
competitor runs there yet: the `bench` environment is not set up on the host. JetPack 7.2.2 (L4T R39.2.2) is still
the newest release for the Thor and every NVIDIA package of its repository is current; the driver moves only with a
JetPack reflash. The newest toolkit it can take is CUDA 13.5 from NVIDIA's SBSA repository beside 13.2, by minor
version compatibility on the 595 driver (features that need an R620 driver will not run): `scripts/thor-upgrade.sh`
installs it and Ubuntu's security updates, holds the L4T packages and refuses any plan that touches the driver, for the
owner to run with sudo. The krn environment already brings CUDA 13.5's runtime and libraries in its own packages.
**Tensor memory, December 9** (owner: "Thor is special and we need a subagent to see how to access TMEM and
understand how to make it accessible in krn easily, comparing with what tlx or tilus do"). The study is
[docs/tmem-study.md](../../docs/tmem-study.md): TLX and Gluon let the compiler place tensor memory, Tilus has the user
allocate and free it, CuTe DSL spells every step, and in all four the hangs come from barrier phases tracked by hand.
The proposal: `acc += a @ b` takes a tcgen05 route in the matrix pass on targets with `Feature.TENSOR_MEMORY`; one
allocation a kernel, made by warp 0 at entry and freed after a block sync on every exit, so it cannot leak; one
descriptor builder shared with `#hopper-wgmma`; the `pipelined` ring's mbarriers from `#hopper-mbarrier-ring`; and a
physical `krn.lang.nv.tcgen05` (`mma`, `commit`, `load`, `store`) over tiles from `zeros(..., space="tensor_memory")`,
a space the frontend and memory model already name and nothing lowers. First milestone: one block's 128 by 256 by 64
bf16 product exact on the Thor, the same source compiled for sm_100a. Unverified: whether libNVVM takes tcgen05 for
compute_110a (inline PTX otherwise). Open for the owner: the blocking alloc under grid sync, early exits, the name
(rule 55's `a` prefix), and whether tensor memory is only ever inferred.
Owner, December 9: "Tmem is used not only on matmul but on attention and other kernels too. We need to think of that.
Experiment it out for real with a few different designs and see what is more suitable and simpler." Measured on the
Thor (study section 6, probes in `tests/hardware/tmem/`): inferred placement (plain Triton) already puts accumulators,
attention's P and MXFP8 scales in tensor memory, but schedules attention 18 to 31% slower than hand placement (Gluon)
and halves on two of four configurations; GEMM is equal; staging a softmax block there instead of rereading it gains
10%. The explicit design's cost is its barriers (about 20 of 50 lines), not placement (about 12). Direction: infer the
accumulator, the P alias, one commit and wait a product and `ld.red`; let a writer place any tile with
`space="tensor_memory"`; never expose allocation, barriers or phases.

### [ ] Shared hardware model {#hw-facts}

#### [ ] Measured device tags {#hw-probe-tags}
**Do.** Owner, 2026-12-07: understand what each device can do by measuring it, one feature tag at a time, as the
Jetson Thor community's probe scripts do, for every CPU and GPU we run on, and put the result on krn.dev as each
device's first analysis. Today the facts are written by hand: `src/krn/facts/targets.py` (warp size, shared bytes,
matrix units per target), `src/krn/facts/peaks.py` (rates) and the leaderboard's `[devices]`. Each tag gets a probe that
measures it on the device and states its unit and method: SIMD or warp width, multiprocessors or cores and their
clocks, registers and shared memory per block and per multiprocessor, cache sizes, line widths and latencies at each
level, memory bandwidth by access pattern, atomics and their widths, the matrix units' shapes and types, the launch
and synchronize floor, and on a CPU its vector widths and core types. The vendor's own query is a cross-check, never
the answer. The table then fills or validates the hand-written facts and names every disagreement. **Check.** One run
writes the tag table for the M4 Pro's CPU and GPU, Grace, the GH200 whole and as a MIG slice, the RTX 5080 and the
GB10, each tag measured or a named refusal, and each disagreement with the facts is fixed or explained. **State,
December 7.** `tests/hardware/device/tags.py` measures with krn kernels on every device `krn.devices()` lists: the
launch and synchronize floor and the queued launch, copy and upload bandwidth, warp lanes, shared bytes and threads a
block (doubled until refused, then bisected), the FMA rate in each float type with sixteen chains a thread, the
product rate in each type through `lib.matmul` with the body it chose, load latency over sets from 8 KiB to 512 MiB
(a random cycle of 128-byte lines, two lengths differenced) and atomic adds spread and to one address. It writes each
beside the driver's and the facts' answers, a capacity with the refusal that bounded it. On the M4 Pro: GPU
launch and synchronize 141 us, queued 4.3; copy 236 GB/s against the facts' 273; 32 lanes; 1,024 threads; FMA 5,110
GFLOP/s in float32, 5,690 in float16, 39 in bfloat16, float64 refused. CPU: 6.4 and 3.3 us; copy 35 GB/s; FMA 141
in float64, 101 in float32, 4.8 in float16, 3.2 in bfloat16. Every FMA gap and the low CPU copy are krn's own code,
not the machine's (docs/leaderboard-bugs.md, December 7: the half FMA emulation, the CPU loop's lane shuffles), which
is the point of measuring through krn. The shared bytes tag reads krn's gate, 32,768 on both, before the device's.
The same run on a whole GH200, its Grace and a 2g.24gb MIG slice found: `_GH100`'s float64 rate in `facts/peaks.py`
is the DMMA tensor rate, twice the vector rate the FMA tag reaches (96%); half FMA runs no faster than float32 on
NVIDIA, since the chains do not pack into HFMA2; Grace's FMA code reaches about 30% of its float64 peak and 15% of its
float32, and `neon` has no rates; krn's copy reaches 60% of the GH200's bandwidth with 4-byte loads and 101 GB/s on
Grace; the slice copies 645 of 1,006 GB/s and reads HBM in 358 ns. Three tags were wrong and are fixed: the latency
chase touched a fixed 16 MiB, which Grace's L3 held, its 128-byte step filled half of each set in Grace's 64-byte
lines, and doubling read the GH200's 227 KiB of shared memory as 128. Rerun, the GH200 reads 232,448 bytes of shared
memory, L2 in 133 to 148 ns and HBM in 330 to 350, Grace its L3 in 31.5 ns and DRAM in 126 to 166, and the product
tag reaches 73 to 77% of the facts' rates through cuBLASLt (docs/leaderboard-bugs.md, December 7). A refusal now drops
the source position before its message, which named local paths. The Jetson Thor's table
(`checks-1207-thor-tags.toml`, every tag measured, no refusal): its GPU launches and synchronizes in 30.6 us, 6.9
queued; copies 221 GB/s against the facts' 273 and uploads 98; 32 lanes, 1,024 threads and 232,448 bytes of shared
memory a block (the driver answers 49,152 without the opt-in); FMA 7,014 GFLOP/s in float32, 6,991 in float16, 7,362
in bfloat16 and 106 in float64; products 78,910, 76,440 and 6,266 GFLOP/s in float16, bfloat16 and float32; a load in
29 ns up to 128 KiB, 149 to 166 from 512 KiB to 8 MiB and 466 to 567 from 32 MiB; atomic adds 71.7 G/s spread and 1.3
to one address in uint32, 22.0 and 0.65 in float32. Its Arm CPU (neoverse_v3ae): 12.9 and 6.6 us; copy 12.9 GB/s; FMA
90 in float64, 121 in float32, 2.1 in float16 and 2.8 in bfloat16 (the half FMA emulation again); products 160, 121
and 119; a load in 1.9 to 2.8 ns up to 512 KiB, 7 to 12 to 8 MiB and 116 to 214 beyond. `facts/peaks.py` has no rate
for sm_110a or its CPU, so only the copy and the capacities were checked. Next: silo and gold, cache sizes from the
latency steps, the matrix units' shapes, then the table on krn.dev. **Survey, December 9** (owner: use the CUDA and
native tools directly to say what each device has; a read of the code, nothing run). The device already answers most
sizes at open (`hw/devices/nv.py`: multiprocessors, warp, threads, grid, registers and shared memory a block), but the
planners read the hand-written row instead (`compiler/admission.py`, `il/passes/tiles.py` read
`facts/targets.py`'s opt-in shared bytes, 227 KiB on sm_90a), and the device reports the 48 KiB default where the
driver also answers `max_shared_memory_per_block_optin`. Asked directly and not yet read: the opt-in shared bytes,
shared bytes and registers and threads and blocks a multiprocessor, L2, cluster and cooperative launch
(`cuda.core` `Device.properties`), a built kernel's registers and local bytes (`cuFuncGetAttribute`), the supported
targets (`nvrtcGetSupportedArchs`), clocks and bus (NVML, which mainboard's probe already reads); Apple's
`supportsFamily` and `maxThreadgroupMemoryLength` are read already, so its M-number table can go; a Mac's CPU
features come from `sysctl hw.optional.arm.*`, which krn leaves empty. No query answers the instruction forms
(wgmma, tcgen05, block-scaled MMA, the FP8 and FP4 kinds) or the ops a clock: those are a probe compile of one
instruction each for the device's target, read back through the kept SASS, and the FMA and product tags above.
Plan: one device facts record built at open from those queries and probes, cached by driver version and device,
that the planners read; the hand-written rows stay only for compiling to a device that is absent, and the tags check
them on every device we own. Thresholds on the compute capability spread through `lib/lib.py`,
`lang/nv/cublaslt.py`, `lang/nv/__init__.py` and `backends/_cuda_python.py` become feature checks. **Owner,
December 9:** "We need to make krn.hw more flexible and easier to use so it adapts to new features and quirks of each
device", and "consider how to specialize the kernels for Thor without losing performance on the others". The Thor
showed the cost of the hand-written rows: one new card took edits in six files (`thor-target.diff`: the target row,
the peaks, the requirement table, the narrow formats and two tests), and two facts the driver answers were still
wrong for it, the opt-in shared bytes and that its memory is the host's (`integrated`, which the size rule ignores,
so the Thor is budgeted as if it had 131 GB of its own). The design, in this order:
1. A device's facts are one record of three layers, each fact naming its source: what the driver answers at open
   (the queries listed above), what a probe compile of one instruction says for the device's target (the instruction
   forms, cached by driver version and device), and what the tags measured (peaks, latencies, quirks such as kept
   subnormals or half FMA that does not pack), cached the same way. The hand-written row is a fourth, lowest layer,
   kept only to compile for a device that is absent; a fact the layers above answer differently is a named
   disagreement, the tags' first output.
2. A quirk is a named fact like any other (`integrated`, `shares_host_memory`, `half_fma_packs`, `subnormals_kept`),
   read by name, so a new card's oddity is one probe and one name, not an `if arch ==` in a planner.
3. Planners read sizes from the record, not from an architecture: tile, block and grid plans take the
   multiprocessors, shared bytes, registers, L2 and bandwidth the device has, so a plan fits the Thor's 20
   multiprocessors and 221 GB/s and the GH200's 132 and 4 TB/s from the same code, and neither loses to the other.
   A `.on(NV["110a"])` variant is for code that differs (an instruction form, a library the device lacks), never
   for sizes.
4. A specialization ships only measured on every device it reaches (README goal 2, December 9), and the speed of
   light (#sol-metrics) says which cells have room left before a variant is written.
**Owner, December 9 (later):** rework the hardware model to "consider these different variations of systems like
Apple, like the DGX Spark, the Gold system, because they are like unified memories", so that "the hardware system can
provide me a table of all the features, like all the kernel features that are going to be available, because this is
going to be used by the compiler", with "a better separation of concerns" so that "the compiler and we have a full
understanding of the hardware, of exactly which features are available in each hardware", "what kind of memory is
available, and also like CPU types, GPU types, NPU, or other kinds of things, if they exist or not". The separation:
`krn.facts.targets.Target` is the instruction set of an architecture and nothing about a machine; `krn.hw` is the
machine, one `Adapter` a device of a kind (CPU, GPU, NPU, software renderer). **State, December 9.** Built, uncommitted:
(1) `hw.MemoryModel`, one per device from its driver's answers: HOST (the CPU, or a software renderer on it), UNIFIED
(Metal's `hasUnifiedMemory`, or an integrated GPU reading pageable memory through the host's page tables: the M4 Pro,
gold's GB10, the Thor), COHERENT (its own memory plus the host's through those tables: the GH200) and DISCRETE
(everything else, which copies and is always correct). `Device.shares_host` is the model's answer, and
`Target.unified_memory`, which said every NVIDIA chip is discrete, is gone. (2) **Owner, December 9 (later still):**
"We can make it simpler. Just by initializing System class we detect and build the tables and the data can be
accessed directly via attributes." Built: `System()` probes the host and every device once a process (cached
detectors; `System.forget()` drops them for `krn.rediscover()`; `System.detect()` is gone) and builds
`system.devices`, one `hw.Capabilities` a device, the CPU first. Its answers are attributes: `features` (a frozenset of
`Feature`), `elements` (each `Dtype` with its `ElementUse`s), `libraries`, `model`, `shares_host`, `shared_bytes`,
`limits`, `memory`, `kind`, `vendor`, `target`; `device.capabilities` is the same object for a runtime device. Each
attribute holds the driver's answer where it gave one, else the hand-written row's; `table()` prints them in six
groups (device, memory, limits, features, elements, libraries) naming each source (`driver`, `table`, `derived`)
and the row's answer where it differs from the driver's. The NVIDIA probe now reads
the opt-in shared bytes, the shared bytes and threads a multiprocessor, L2, and cluster and cooperative launch (as
`clusters` and `grid_sync`); the Mac's CPU reports its Arm features from `sysctl hw.optional.arm`; Arm CPUs have the
vendor `arm`. (3) The Apple Neural Engine is a device of kind NPU (`hw/devices/apple_npu.py`), and the DRM probe no
longer lists platform cards without a PCI vendor as GPUs (the Thor's host1x bus and display controller took aliases
1 and 2, so its GPU is alias 1 now). Checked: the tables on the M4 Pro, gold and the Thor, read UNIFIED from the
drivers' answers, the driver's opt-in shared bytes equal to the rows (101,376 on the GB10, 232,448 on the Thor), and
`tests/integration/test_capabilities.py` (a kernel writes the caller's own array exactly where the table says the
device reads host memory in place, and the compiler admits float64 exactly where the table lists it) passes on the
three. DISCRETE was read live on pedro-cvlab's RTX 5080 and RTX 4090 (the 4090's driver answers no clusters); COHERENT
is not seen live (the GH200's login is down). **Also built, December 9:** (4) the compiler reads the driver-corrected
target: `Adapter.row` is the hand-written row, `Adapter.target` is `row.refined(feature_facts, shared_bytes=opt-in,
warp_size=subgroup)` (a driver that agrees gives the row back), and `Device.target` is that target;
`Target.fingerprint` keys `Lowered` and the tuning database (old tuning entries stop matching), `Module` takes the
target instead of rebuilding it from the arch, and backends admit by arch (`Backend.admits`). On gold the driver adds
clusters to sm_121a's row, and a two-block cluster exchange and a grid sync ran. (5) `hw.devices.probe.probe_compile
(device)`, the probe-compile source (`Source.PROBE`): one public-API kernel a feature compiled through
`Kernel.explain`, never launched, cached in memory and on disk, 0.3 to 2 s a device cold. Most of its `no` answers are
krn's own capture gates reading the row, so only a `yes`, or a disagreement, is evidence. (6) The CPU reports its
caches by cluster, line size, vector and streaming-vector widths; NVIDIA its bus width, memory clock, ECC, registers
and blocks a multiprocessor and constant memory; the Neural Engine its generation (`h16g`) and 16 cores; the Apple GPU
32 lanes (a pipeline of a kernel in macOS's own `default.metallib`, None where that is missing). **Then, the same
day**, on the owner's answer to the open items ("We need to make krn support the unique Thor features, not block
scaled like rtx 5080. The other suggestions are approved."): (7) each matrix flag names one instruction family (PTX ISA
9.5): `ASYNC_MMA` is `wgmma` (sm_90a alone), `TENSOR_MEMORY` the whole `tcgen05` family with its block-scaled kinds
(sm_100a, sm_103a, sm_107a, sm_110a), `BLOCK_SCALED_MMA` the warp-level `mma.sync` with scales (sm_120a, sm_121a). The
datacenter rows had claimed both `ASYNC_MMA` and `BLOCK_SCALED_MMA`, which none of them has. (8) `krn.lang.nv.tcgen05`,
the first slice of Thor's own matrix path: `alloc`, `relinquish`, `dealloc`, `descriptor` (K-major, no swizzle),
`mma`, `mma_scaled` (`kind::mxf8f6f4`, an e8m0 scale per 32 of k), `commit`, `load`, `store` and the fences, gated by
`TENSOR_MEMORY`. Examples 653 (bf16, 128 by 64 by 64) and 654 (e4m3 with e8m0 scales) are exact against NumPy on
Thor, refuse by name on the M4 Pro, and leave the RTX cards' block-scaled example 647 passing. (9) The table holds the
CPU's cores, vector widths, line size and caches, and names a probe compile's answer where it differs from the one
kept (`hw.devices.constants.PROBED`, filled by `probe_compile` when it runs; `System()` never compiles). (10) GB10
reports its memory's transfer rate as its clock (8533 MHz, where Thor reports 4266 for the same LPDDR5X), so its peak
is now 273 GB/s, NVIDIA's figure, not 546. (11) The planners keep the row's `resident_blocks` (2048
on NVIDIA, 64 on Apple). The device's capacity (compute units times blocks a multiprocessor) was slower in an A/B in
turn on both cards: the RTX 4090 at 3072 by 3 to 4% on GM_05 in 16-bit (faster by 4 to 7% on batched l1 norm and
MSE), the RTX 5080 at 2016 by 10 to 12% on GM_05 and batched l1 norm, and `min(row, device)` the same on the RTX 5080
(rows in `evidence/bench/chunks-1209`, in the lake). The sweeps point to a rule by row count, not by capacity:
batched l1 norm gains with more chunks a row on both cards and the M4 Pro (20% at 256 on Apple), GM_05 loses.
**Open:** `tcgen05` beyond the first slice (two-block `cta_group::2`, TMA or `tcgen05.cp` feeding tiles and
scales, swizzled layouts, the mxf4 and nvf4 kinds, `kind::i8`, `tcgen05.ld.red`), then `@` routed through it with a
pipelined body; the Thor row (sm_110a) still lives in `tests/hardware/thor-target.diff`;
`compiler/lifetime.py` does not see through the casts of mixed `int` and `u32` indices, so a strided shared write needs
`T.u32(n)` or capture calls it a race.
pedro-cvlab opens both its RTX 5080 (sm_120a) and its RTX 4090 (sm_89) since `scripts/cvlab-driver-fix.sh` rebuilt the
620.70.10 module on December 9.

### [ ] PyTorch and MLX {#hw-interop}
Depends: #framework-memory

### [ ] Vulkan option {#hw-vulkan}

### [ ] Compiler reuse experiment {#mod-compiler-trial .research}

#### [ ] Bounded proposal {#mod-compiler-proposal .research}
Depends: #arch-contract #mod-stage-schema

#### [ ] Compiler evidence {#mod-compiler-evidence .verify}
Depends: #arch-contract #mod-stage-schema #mod-compiler-proposal

### [ ] Tenstorrent and Qualcomm {#hw-tenstorrent-qualcomm .research}
DEFERRED (owner, 2026-11-11): Apple and NVIDIA come first; other vendors wait for their hardware. Tenstorrent (open TT-Metalium) is not SIMT: Tensix cores run separate reader, compute and writer kernels over circular buffers and a network-on-chip, so a row must be able to lower at tile or kernel level (#backend-tile-rows), not only at scalar level. Qualcomm (Hexagon and Adreno) needs the same study. **Do** (when hardware arrives): study the programming model first, then add the Target, Dialect and Backend through #op-generality, which must need no core edit.
