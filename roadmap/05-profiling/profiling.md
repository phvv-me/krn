## [~] krn.profile — Common measurement {#profiling}
Gate: Stable launch identities and runtime ownership.
Refs: 106, 107, 109, 119, 120, 39

### [x] Common event model {#profile-events}
Refs: 106, 107, 109, 119, 120, 39, 36

Represent host spans, device kernels, copies, stream/context IDs and correlation; bounded buffers must expose dropped records. Record clock domain, calibration scope, context and stream correlation plus dropped records before joining host and device events into a timeline.

### [~] CUPTI provider {#profile-cuda}
Depends: #profile-events #cuda-python-backend
Refs: 106, 107, 109, 119, 120, 39, 36

Accepted 2026-11-07 by the manager, on these reviews:
- profile reviews 1 and 2;
- the review of the default-session gaps (N1 to N4: the activity gap under Nsight Systems, the unavailable marker, spans of launches that raise, the uid-free ncu row);
- the review of the counters change (opt-in before the facts read, EAFP permission, one remedy).
And on the full card batch r5, source a45a8a68: pedro-cvlab job 1568 and crimson 2179 with 0 failures, silo 214 with 1. That one, `test_overhead`'s CUPTI/nsys ratio of 1.33, belongs to #profile-overhead. The rows are in the tree, and committing them waits for the owner.

**Do.** Finish the CUPTI provider of `krn.profile` for kernels that the cuda-python backend launches. The `perf` extra supplies cupti-python and nvtx. Each kernel, copy and memset record joins its host launch through the CUPTI correlation id, names the krn kernel, and maps its stream to the krn `Stream` that issued it. NVTX marks each launch. Missing counter permissions and a competing CUPTI subscriber are reported as unavailable, with their reason, never as an empty profile.

**Needs.**
- `src/krn/profile/providers/nvidia/`: `tracer.py`, `collector.py`, `delivery.py`, `refusal.py`, and the cupti-python names in `bindings/_cupti.pyi` (`activity_enable`, `activity_register_callbacks`, `activity_flush_all`, `activity_get_num_dropped_records`, `get_stream_id_ex`, `get_context_id`, `get_timestamp`).
- `Profiler`, `Activity`, and `Feature.ACTIVITY`, `Feature.MARKERS` and `Feature.COUNTERS` (`profile/session/enums.py`); #profile-events.
- The launch path: `backends/cuda_python.py` and `krn._internals.cuda` (`core_stream.py`, `core_kernel.py`). The printer names the cubin's entry after the kernel (`define ptx_kernel void @<name>` in `_internals/nvvm/function.py`), so CUPTI's kernel name is the krn name.
- The krn env carries cupti-python 13.4 and nvidia-cuda-cupti 13.4. Torch interop stays in `krn-interop`, apart from it (the cuda-python-runtime (torch) ruling).
- `tests/profile/test_cupti.py`, `test_native.py` and `test_device.py` (manager, 2026-11-07: the old names are gone).
- Hardware counters need the driver's profiling permission for users who are not root. Only root can grant it, so the owner does. Activity tracing needs no permission.
- Amended 2026-11-07 by the manager, after the owner wrote: "Maybe we could have root and root unneeded options because I don't know if we will be able to get this access for any card." There is no option: the machine decides.
  - Every session fills what needs no permission: CUPTI activity, the cubin's registers, shared and local bytes, theoretical occupancy, and NVML samples.
  - Counter sections run where the permission exists. Elsewhere they read "counters unavailable: <reason>; <remedy>". An explicit `Feature.COUNTERS` request without it is refused.
  - All our cards run R615 drivers. From R610 on, root grants counters per user through the driver's capability nodes (`/dev/nvidia-caps/nvidia-cap<minor>`, minors in `/proc/driver/nvidia-caps/sys-minors`), with no reboot. `RmProfilingAdminOnly` reflects only the `NVreg_RestrictProfilingToAdminUsers` regkey. So krn decides by trying, and explains `ERR_NVGPUCTRPERM` or `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`; it never reads that flag.
  - The remedy names both ways: the capability grant, or the regkey with an initramfs rebuild and a reboot.
  - On 2026-11-07, pedro-cvlab allows counters; crimson and silo do not.

**Deliver.**
- The kernel record of a cuda-python launch carries the kernel name, the target, the launching `Stream` and the correlation id of its launch span. The `Stream` comes from `get_stream_id_ex` on the cuda.core stream handle. Copies and memsets that the backend issues join the same way.
- Under `Feature.MARKERS`, each launch sits in an NVTX range named after its kernel.
- When another subscriber holds CUPTI (Nsight Systems attached, for example), `Feature.ACTIVITY` is unavailable with that reason. The profile never presents zero kernels as a measurement.
- A counter request without the permission is unavailable, with the reason and the owner's remedy.
- Dropped records are counted per flush, as #profile-events defines.

**Check.** `T tests/profile/test_cupti.py` runs device-free rows on the Mac: fake CUPTI records join fake launch spans by correlation id, and a refused subscription becomes the unavailable result. On crimson GPU 1, pedro-cvlab and silo, it runs under `Profiler(features=Feature.SPANS | Feature.ACTIVITY | Feature.MARKERS, activities=Activity.KERNEL | Activity.MEMCPY)`. Two launches of `saxpy` (tests/kernels/admission.py) on two streams, plus one host-to-device copy, give two kernel records named `saxpy`, each on its own stream and joined to its launch span. They also give one copy record, one NVTX range per launch and zero dropped records. After clock calibration, each device interval starts after its launch span starts. Pass: the file passes on the Mac and on all three cards.

### [ ] Metal provider {#profile-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 36

Validate available counter sets, sampling points and timestamp conversion, rejecting invalid samples and distinguishing command-buffer timing from per-kernel measurements.

### [ ] AMD provider {#profile-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 37

Build the ROCprofiler adapter against versioned fixtures in M3, leaving hardware execution and counter certification unverified until an AMD runner is admitted.

### [ ] Intel provider {#profile-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 38, 55, 36

Build and fixture-test the Level Zero tracing and metrics adapter, leaving hardware qualification pending until an accessible Intel device passes fresh admission; a historical silo inventory does not establish current access.

### [ ] CPU provider {#profile-cpu}

DEFERRED (manager, 2026-11-07): returns with the llvmlite CPU backend; the launch-record pipeline that served the retired C route is removed until then (profile review 1, F6)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39

Separate wall time, process CPU time and hardware counters. Missing permissions yield an actionable unavailable result.

### [ ] Profiler validation {#profile-overhead}
Depends: #profile-cuda #profile-nsight
Refs: 106, 107, 109, 119, 120, 39

Measure record/event overhead and loss; validate occupancy, spills, bandwidth and divergent-access warnings against vendor tools. Never compare instrumented candidate time with uninstrumented baseline.

### [~] Profiling cleanup {#done-profile}
Refs: 106, 107, 109, 119, 120, 39

Historical: the CPU, Metal and C-route CUDA timing it described went with the C route (2026-11-06). The current CUDA state is #profile-cuda and #profile-nsight.

### [ ] Compilation stages {#mod-stage-profile .contract}
Refs: 181, 182

Expose capture, lowering, compiler, cache lookup, module loading and first-launch spans without merging them into one compilation time.

#### [ ] Stage record {#mod-stage-schema .contract}
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 181, 182

Define nested host spans and cache outcomes with source, compiler, device and numerical-policy identities without summing overlapping spans twice.

#### [ ] CPU trace {#mod-stage-cpu .verify}
Depends: #profile-events #mod-stage-schema
Refs: 106, 107, 109, 119, 120, 39, 181, 182

Instrument one installed CPU kernel through first compilation and warm-cache replay with correct stage boundaries and missing-stage labels.

#### [ ] Device trace {#mod-stage-gpu .verify}
Depends: #profile-events #mod-stage-schema
Refs: 106, 107, 109, 119, 120, 39, 181, 182

Instrument one kernel on the cuda-python backend through first compilation (print, libNVVM, PTX to cubin, cache lookup, module load) and warm-cache replay, and separate host submission from completed device work. The Apple GPU backend (Mojo) gets the same trace when it exists.

### [~] Nsight Systems and Nsight Compute {#profile-nsight}
Depends: #profile-cuda #debug-lineinfo

Accepted 2026-11-07 by the manager, after the counters review and the full card batch r5. `tests/profile/test_nsight.py` passes on all three cards:
- pedro-cvlab reads ncu's counters;
- crimson and silo refuse them with `ERR_NVGPUCTRPERM`, and krn's own columns stay filled.
Where Nsight runs live (mainboard.profile, or a plain `mb run` line) stays the owner's choice. Today the documented way is the `mb run` lines in `examples/working/profiling/README.md`. The owner may grant counters on crimson and silo; the two ways are in #profile-cuda.

**Do.** Run Nsight Systems (`nsys`) and Nsight Compute (`ncu`) over krn programs on the cuda-python backend through mainboard, and make krn's kernels legible in both. The nsys timeline shows each launch as an NVTX range and a kernel named after the krn kernel. ncu selects a kernel by that name, and its source page shows the Python lines.

**Needs.**
- Today mainboard.profile drives CUPTI activity and NVTX (packages/mainboard/src/mainboard/profile/providers/nvidia/tracer.py) and has no nsys or ncu runner: `rg -w "nsys|ncu" packages/mainboard/src` finds nothing. The first step settles with the owner where the runner lives. It can live in `mainboard.profile`, as the owner's scope names it, or be a plain `mb run --env krn nsys profile ... python <script>` line, since `mb run` passes any command line through. Either way, krn gains no command line (krn/krn.py/CLAUDE.md).
- nsys and ncu are not wheels of the stack, since cuda-toolkit's extras ship neither. They come from each host's Nsight install. Confirm both, with their versions, on the three cards with `mb host list <host> --facts`.
- ncu reads hardware counters, so it needs the driver's profiling permission for users who are not root. #profile-cuda names the two ways root grants it; the owner grants it on crimson and silo. Where nobody grants it, the row expects the refusal and checks krn's own columns (manager, 2026-11-07).
- Under nsys, krn's own CUPTI subscription is the competing subscriber that #profile-cuda reports.
- `examples/working/profiling/timing/01_profile.ipynb`. `mb data lake ingest` keeps the reports and `mb data query` reads their tables.

**Deliver.**
- One documented way to run each tool over a krn script on each card, in the place the first step chose. The `.nsys-rep` and `.ncu-rep` (or `.ncu-repz`, which ncu 2026.3 writes by default) files go into the lake with `mb data lake ingest`, with their exported tables (`nsys stats`, `ncu --import ... --csv`) beside them.
- In nsys, krn's launches show as NVTX ranges named after their kernels (#profile-cuda). `ncu --kernel-name <name>` selects a krn kernel by its own name.
- A table per card in the lake under krn/krn.py/tmp/profile-nsight/<host> (and krn/krn.py/tmp/profile-overhead/<host> for the duration comparison; manager, 2026-11-07). It compares the CUPTI kernel durations of #profile-cuda with nsys's for the same launches. It also compares ncu's registers per thread, local (spill) bytes and theoretical occupancy with what `krn.profile` reports from the cubin and the occupancy API; achieved occupancy is ncu's alone, read from counters (manager, 2026-11-07). #profile-overhead validates against this table.

**Check.** On crimson GPU 1, pedro-cvlab and silo, `T tests/profile/test_nsight.py` uses a script that launches `saxpy` (tests/kernels/admission.py) twice. Under `nsys profile --trace=cuda,nvtx`, the export holds one NVTX range and one kernel named `saxpy` per launch. Under `ncu --kernel-name saxpy` (line tables are always on), the export names `saxpy` with krn's launch geometry, and its source page names the kernel's Python file. A host that lacks a tool is a gap that keeps the task open, never a pass. Amended 2026-11-07 by the manager, after the owner's root-and-no-root decision (#profile-cuda): a host that grants no counters runs the row too. It expects ncu's refusal by name with both remedies, and krn's own columns (registers, theoretical occupancy, local bytes) filled from the cubin. Pass: the file passes on all three cards, with counters read on at least one card that grants them (pedro-cvlab today).

### [ ] Measurement without counters {#profile-open}
Depends: #profile-cuda #debug-lineinfo

The owner, 2026-11-07: "I don't know if we will be able to get this access for any card." This item grows the view krn gives where the driver grants no counters, on any vendor, with no option to choose it.

**Do.**
- Region timers written by the compiler. A kernel region (a `with krn.region(...)` block, or a loop the profiler names) reads the device clock at entry and exit: `llvm.nvvm.read.ptx.sreg.globaltimer` and `clock64` on NVIDIA. Each warp writes its pair to a buffer that the launch allocates, and the profile reads per-region cycles and their spread across warps. Prior art: Triton's Proton intra-kernel mode, and KPerfIR (arXiv 2505.21661).
- A roofline from krn's own IR. The compiler counts the global bytes each launch loads and stores and the FLOPs it issues. Over the CUPTI duration, the profile reports achieved bandwidth and throughput against the card's peak from `krn.hw`. These are compulsory bytes, so they bound DRAM traffic from below; the report says so.
- No in-process counter reader exists yet (the CUPTI range profiler, PM sampling). `Feature.COUNTERS` on a GPU is refused for that reason, and building the reader is its own later item.

**Check.** On the three cards, with counters refused on crimson and silo, and granted on pedro-cvlab:
- region cycles of a two-region kernel sum to within 10 % of its CUPTI duration;
- the instrumented build's timed region cost is reported;
- the roofline's bytes for `saxpy` equal 12 bytes per element;
- where ncu runs, its DRAM bytes are at least the compulsory count.
