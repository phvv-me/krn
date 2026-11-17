## [~] krn.atomics — Ordering and scope {#atomics}
Gate: Array address spaces and numerical special-value rules established.
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90

### [~] Define one operation contract {#atomic-contract}
Refs: 22, 23, 25, 28, 32

Specify return-old versus return-new, operand/result dtype, alignment, address space, scope and ordering.

Triage, 2026-11-12: built, its proof to redo. frontend/atomic.py docstring, check_atomic, DEFAULT_ORDER and SPACE_SCOPES state return-old, dtype, alignment, space, scope and order; examples/working/400 exit 0 on apple_m4 (verifier run). Next proof: Owner accepts the written contract at the milestone review; no build.

#### [~] Ordering validation {#atomic-orders}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23, 25, 206

Validate load/store/RMW order combinations and compare-exchange success/failure ordering. Do not map acquire/release to relaxed silently. Freeze public order and scope defaults and legal compare-exchange ordering pairs, then require those fields in typed IR before backend lowering.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): atomics stay relaxed with fences for handoffs; no order= or failure= parameter.

State, 2026-11-13: decided and built as one order: every atomic is relaxed and a handoff that publishes other memory takes a fence (`thread.fence_*`); `check_atomic` refuses what the typed IR cannot order (`frontend/atomic.py`). Open: acquire, release and seq_cst spellings, if ever admitted.

#### [~] Scope validation {#atomic-scope}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23, 25, 206

Distinguish thread/subgroup/workgroup/device/system participants. Validate allocation coherence and host/peer support; a device-scope operation cannot satisfy a system-scope request.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): scope stays inferred from the memory space until a system or peer case exists.

State, 2026-11-13: `MemoryScope` infers BLOCK on a shared array and DEVICE on global memory and `covers` validates it (`frontend/atomic.py`). Open: the system scope with a host or peer.

#### [~] Value cases {#atomic-values}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23, 25, 206

Specify NaN, signed zero, overflow, CAS bit comparison and weak-CAS spurious failure. Floating atomicity does not imply deterministic update order.

Triage, 2026-11-12: built, its proof to redo. Specified in code: NaN and signed-zero rules in frontend/atomic.py _maximum/_minimum; NaN test test_a_running_maximum_drops_a_nan_contribution in tests/integration/test_atomics.py; overflow and strong bitwise CAS in the module docstring; signed-zero and overflow tests absent (proof only). Next proof: Integration test on every device: running max and min over +0.0, -0.0 and NaN; float add overflowing to inf; CAS with expected -0.0 against a +0.0 element fails; winners under contention equal one pe….

### [~] CUDA lowering {#atomic-cuda}
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23

The planner and the NVVM printer agree (manager, 2026-11-07): float32 add and subtract on NVIDIA are a compare-and-swap loop at every scope, exact with subnormals kept, because the native atom.add.f32 flushes and LLVM 22 has no noftz spelling (krn writes no inline PTX). Integer and float add at block and system scope print through the NVVM scoped intrinsics so the PTX keeps .cta and .sys; unsigned min and max there use a compare-and-swap loop. A per-operation `fast.atomic_add` for the native flushing form is a later item. Test alignment and scope in the PTX, not only instruction compilation; the card rows check contention counts and subnormal sums against the emulator.

Triage, 2026-11-12: built, its proof to redo. _internals/nvvm/atomics.py: _loops sends f32 add and sub to a CAS loop at every scope; _intrinsic routes int add and f32 add at block and system scope to llvm.nvvm.atomic.*.gen with .cta or .sys; unsigned min and max outside device run a loop; the PTX scope and alignment test named in the Contract…. Next proof: Integration test: float32 atomic add over subnormal inputs equals the exact Fraction sum on sm_86, sm_89 and sm_120a; PTX check that block-scope adds print .cta and system-scope adds print .sys, from….

### [-] HIP lowering {#atomic-hip}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 25, 113

Audit native versus CAS paths by dtype, architecture and memory allocation. Preserve safe floating-atomic defaults; reject unsupported system coherence rather than inheriting a silent downgrade.

Retired, 2026-11-13: AMD is out of scope (owner, 2026-11-13).

### [-] Intel lowering {#atomic-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 31

Use the documented Intel atomic semantics as reference: supported orders/scopes, atomic64 capability, address-space assertions and weak forward-progress limits.

Retired, 2026-11-13: Intel is out of scope (owner, 2026-11-13).

### [~] Metal lowering {#atomic-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90

Gate Apple GPU atomic type, operation, ordering, scope and address space by the installed Mojo version and device, distinguishing newer Metal 4.1 orderings from older relaxed-only restrictions.

Triage, 2026-11-12: built, its proof to redo. AIR re-scope supported by route.md:5 and apple.md; ordering owned by math-metal41 (roadmap/README.md:100); Apple native rows in frontend/atomic.py NATIVE table verified; triager's citation that catalog.py maps acq_rel to seq_cst is wrong (catalog.py has no such mapping); status unaffected. Next proof: Apple integration check of integer and float atomics under contention on the M4 Pro; the ordering part moves to math-metal41.

### [~] CPU lowering {#atomic-cpu}
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 62, 25, 206

Use the matching host atomic memory model; forbid ordinary loads/stores masquerading as atomics. Check widths/alignment and lock-free assumptions.

State, 2026-11-13: `test_atomics.py`, `test_atomic_contention.py` and `test_atomic_litmus.py` run on `neon`.

### [~] Contention and publication cases {#atomic-tests}
Refs: 34, 28

Use exact integer histograms, CAS winner/return-value checks and bounded message-passing tests. For floats, validate permitted outcomes plus error bounds; do not demand one serial order unless the policy requires it.

#### [~] Publication litmus {#atomic-publication}
Depends: #atomic-cpu
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 34

A successful release/acquire handoff makes its payload visible; test required participants and allocation types.

#### [x] Deterministic path {#atomic-deterministic}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 34

Reject floating atomic reductions under a required repeatability contract unless ordering is established, or select a staged reduction that meets it.
