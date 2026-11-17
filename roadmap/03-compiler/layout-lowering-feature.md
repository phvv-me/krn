## [~] Layout lowering {#layout-lowering-feature}

### [~] Strided ABI {#layout-lowering .contract}

Carry validated byte strides and base offsets through capture, launch descriptors and backend addressing without implicit densification.

State, 2026-11-13: children: the ABI accepted, CPU, CUDA and Metal active.

#### [x] IR descriptor {#layout-ir-abi .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #ir-grammar
Refs: 61, 32, 26

Add shape, stride, offset and bounds fields to the tensor ABI with explicit integer widths and serialization round trips.

#### [~] CPU addressing {#layout-cpu .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi
Refs: 61, 32, 26

Lower positive-strided reads and writes using the accepted descriptor and reject out-of-span access before dispatch.

State, 2026-11-13: positive-strided host views are read exactly on `neon` (`test_transpose_views.py`, `test_num_layout_case.py`, example 107).

#### [~] CUDA addressing {#layout-cuda .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi
Refs: 61, 32, 26

Pass strides and offsets to CUDA kernels and preserve view metadata across uploads and launch marshalling.

Triage, 2026-11-12: built, its proof to redo. runtime/cuda_launch.py flatten yields the view's element strides and element offset (lines 75-86); __cuda_array_interface__ uses the view's strides and byte offset (cuda_backend.py 318-328); numpy() and from_numpy keep strides (lines 352-367, 569-575). tests/integration/test_transpose_views.py exis…. Next proof: The same test in the next card round on the current tree.

#### [~] Metal addressing {#layout-metal .contract}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi
Refs: 61, 32, 26

Pass strides and offsets to Metal kernels while retaining the underlying buffer and validating its accessible range.

Triage, 2026-11-12: built, its proof to redo. runtime/metal_backend.py keeps each view's byte strides and offset, and from_numpy keeps them (lines 483-503, 579-591). The accessible-range check (view.require_within, _internals/layout/view.py:196) runs on the shared argument path (runtime/arguments.py:126). /tmp/krn/hardware-run.log (2026-11-11)…. Next proof: Replace the deferral note with the AIR route; the Apple run of test_transpose_views is the proof.

### [~] Layout transforms {#layout-algebra .contract}
Depends: #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150

Implement compose, tile and reshape operations with address-equivalence tests and explicit physical span versus logical size.

### [~] Thread mapping {#layout-thread-map .contract}
Depends: #layout-algebra
Refs: 199, 150

Keep lane ownership and shared-memory swizzles separate from logical tensor strides and verify bijection, bank constraints and barriers before choosing optimized mappings.

### [~] Layout case {#num-layout-case}
Depends: #num-native #api-views #example-case-contract #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150, 40

Verify equivalent contiguous and positive-strided device views preserve the declared numerical promise while recording actual launch strides and refusing a helper that densifies the input. Blocked until public device views preserve offsets and strides; a strided host array alone is not evidence.

State, 2026-11-13: `tests/integration/test_num_layout_case.py` passes on the Mac. Open: the device-view rows on a card.

### [~] Bounded tile slices {#layout-bounded-slices .contract}
Depends: #layout-ir-abi #layout-algebra
Refs: 150

Capture a constant-capacity tile with a runtime valid extent for bounded range slices, preserving matching K validity in dot and M/N validity in stores; reject an unprovable capacity instead of treating a clipped Python slice as a proof of safe hardware masking.
