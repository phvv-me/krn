## [~] krn.profile — Common measurement {#profiling}
Gate: Stable launch identities and runtime ownership.

### [x] Common event model {#profile-events}

### [~] CUPTI provider {#profile-cuda}
Depends: #profile-events #cuda-python-backend

### [ ] One call, host and device together {#profile-call}

Owner, 2026-12-06: "we should rethink and improve krn profiler to run on top of cprofile and cupti and so on".

Today the host and the device are read by separate tools that meet only through named spans. The host has `span`
regions and cProfile; the devices have the CUPTI collector, the Metal collector and `perf`, and Nsight
Compute runs in a subprocess for counters. A question that crosses them needs a probe of its own, and a host-only
reading can mislead. On December 6 the host floor table counted about four launches a library call, dividing
`Hot.take`'s calls by six. Counting `PinnedCall` calls under cProfile, and CUPTI's kernel records, shows one launch
a call; the rest is host work around it ([anatomy, the host floor](anatomy.md#anatomy-host-floor)).

The profiler becomes one session over the standard collectors, each Python's or the vendor's own, joined on one clock:

1. The host: cProfile, through `sys.monitoring`, for every function's self time and calls. A profiled batch gives
   only proportions, which divide an uninstrumented steady time, as tool 13 does.
2. NVIDIA: CUPTI activity records (kernels, copies, memsets) and the driver API's records (`cuLaunchKernel` and the
   allocations), joined by their correlation ids, so each kernel names the call that queued it and the wait between
   the API's return and the kernel's start.
3. Apple: the Metal collector's GPU start and end of each command buffer.
4. The CPU: `perf` counters where the kernel allows them; the launch itself is host work, which cProfile sees.
5. Counters, the tier that needs root or the profiling permission: CUPTI's range profiler or Nsight Compute, as
   `providers.nv.nsight.counters` reads them now.

Its result is per call: the steady wall time, the host's time by module, the kernels and copies a call by name with
their device time, the device's busy time, and whether the host or the device bounds the call. It exports to the
`Profile` and Perfetto the package has.

1. [x] `profile_call(fn, device=...)` gives a `CallProfile` (`profile-tools.diff`, December 6). It reads three
   batches, so that no collector times another: the steady batches alone; one under the device's collector alone
   (`Profiler.capture`), giving each kernel's launches and device time a call, the union of their intervals and that
   batch's own time a call; and one under cProfile alone, whose self times divide the best steady batch by module. A
   first version read cProfile inside the capture, and both readings were wrong: on gold `Profiler.marked` took 80%
   of the layer norm's host time, and on the M4 Pro the device's busy time came out above the wall time, since a
   slowed host batches launches into command buffers otherwise. Over the host floor table's calls it gives one kernel
   a call on the GB10 and the M4 Pro, and on the GB10 a device busy for 1 to 2 µs of calls that take 12 to 31: those
   cells are bound by the host.
2. [ ] The driver API's records joined to the kernels by correlation id: the launch wait and the allocations a call.
3. [ ] Each kernel's Python caller, read at the launch site: the krn function that queued it.
4. [~] Each collector's overhead against the uninstrumented time on the GB10, GH200 and M4 Pro
   ([validation](#profile-overhead)). On the GB10 a traced call cost 13 to 15 µs more than the steady one, three to
   four times the call itself, and almost none of it was CUPTI's: `Profiler.marked` asked the driver for the
   launched function's facts at every launch, read the CUDA context for the stream's CUPTI id and tested the
   session's feature flags twice. `trace-cost.diff` keeps each function's facts by card and geometry, each stream's
   id for the session and the flags from the session's start, and the overhead falls to about 10 µs (vector add 4.4
   µs steady and 13.8 to 16.6 traced, the layer norm 17.4 and 27.3). What is left is the span's record, CUPTI's
   correlation push and pop, the `ExitStack`, CUPTI's own work in the driver and the decoding of its records in
   Python on its delivery thread. On Metal the collector sees only command buffers that pass `observe`, so a call
   whose General picks an MPSGraph body (cumsum's `mpsgraph_scan`) records no kernel; and while it observes, each
   launch runs in a command buffer of its own (vector add 3.6 µs steady, 28.4 traced).

### [ ] Metal provider {#profile-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #profile-events

### [ ] AMD provider {#profile-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #profile-events

### [ ] Intel provider {#profile-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #profile-events

### [ ] CPU provider {#profile-cpu}

DEFERRED (manager, 2026-11-07): returns with the llvmlite CPU backend; the launch-record pipeline that served the retired C route is removed until then (profile review 1, F6)
Depends: #profile-events

### [ ] Profiler validation {#profile-overhead}
Depends: #profile-cuda #profile-nsight

### [~] Profiling cleanup {#done-profile}

### [ ] Compilation stages {#mod-stage-profile .contract}

#### [ ] Stage record {#mod-stage-schema .contract}
Depends: #profile-events

#### [ ] CPU trace {#mod-stage-cpu .verify}
Depends: #profile-events #mod-stage-schema

#### [ ] Device trace {#mod-stage-gpu .verify}
Depends: #profile-events #mod-stage-schema

### [~] Nsight Systems and Nsight Compute {#profile-nsight}
Depends: #profile-cuda #debug-lineinfo

### [ ] Measurement without counters {#profile-open}
Depends: #profile-cuda #debug-lineinfo
