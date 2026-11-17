## [~] Host launch API {#launch-1}

### [~] Public launch surface {#launch-public-surface}
Depends: #api-launchers #device-aliases
Refs: 482, 175

Expose the requested types and host namespaces plus krn.device selectors without exporting private runtime modules, keeping imports lazy for unused vendors.

- Case: Import public names on CPU-only installation without importing CUDA/Metal packages; inspect \_\_all\_\_ and diagnostic missing backend.

Triage, 2026-11-12: partly built. Missing: the CPU-only install case; the missing-backend diagnostic run; a committed subprocess integration test.

### [x] Placement precedence {#launch-placement}
Depends: #device-selection #device-argument-access #launch-owned-arrays #launch-placement-decision
Refs: 485, 152, 478

Resolve explicit launch selection, explicit device scope, unique resident input and startup default in that order without moving operands.

- Case: No scope + x on GPU2 selects GPU2; with GPU1 + x GPU2 errors; explicit GPU2 inside GPU1 scope + x GPU2 succeeds if no conflicting explicit stream; x GPU1+y GPU2 errors.

### [x] Device scopes {#launch-device-context}
Depends: #device-cache
Refs: 419, 482

Implement nested task-local device scopes with no mutation at handle construction and correct token restoration across exceptions and coroutine interleaving.

- Case: Two asyncio tasks with different device scopes await and resume without changing each other's device; constructing d2 inside d1 scope changes nothing; nested reentry of the same handle restores correctly.

### [!] Native context binding {#launch-driver-rebind}
Depends: #device-cache #launch-device-context
Refs: 482, 481

Bind or verify the correct native context at driver boundaries rather than assuming a once-per-thread boolean remains valid.

- Case: A→B→A on one thread and a foreign-library context switch restore the intended context; a compile worker and a cleanup worker bind their own context; use driver doubles for control flow and real admitted GPU for qualification.

### [x] Typed launch selectors {#launch-selectors}
Depends: #api-launchers #launch-placement #launch-shorthand-contract
Refs: 480, 483, 488

Accept Device and typed launch controls separately from declared Config bindings and kernel arguments while retaining lazy immutable wrappers.

- Case: k\[d](x, maskfn=fn), k\[cfg](x), k\[d](cfg,x) and a kernel parameter named device bind unambiguously; bare integer or mixed tuple selection errors; making k\[cfg] under device A does not permanently select A.

### [x] Input ownership {#launch-owned-arrays}
Depends: #return-structure #device-cache
Refs: 175, 487, 482

Attach common physical device/context ownership to krn and imported arrays, excluding compile-time metadata and host scalar constants from input-device inference.

- Case: Two same-architecture GPU handles remain distinct; CPU tensor owner is CPU alias0; DLPack imported pointer uses producer device; an unknown pointer owner refuses inference.

### [x] Stream validation {#launch-stream-owner}
Depends: #device-stream-validation #launch-placement
Refs: 484, 152, 482

Extend the existing device-stream-validation task to reject same-vendor wrong-device streams before submission and scope defaults per resolved device.

- Case: CUDA stream from GPU1 cannot launch on GPU2, even with peer-memory access; ordinary default stream selection follows the resolved device; retain existing Metal ownership behavior.

### [~] Result completion {#launch-result-readiness}
Depends: #return-structure #launch-owned-arrays
Refs: 152, 487, 483

Return launch-planned arrays with producer completion and lifetime metadata so chained consumption and host reads cannot bypass checked failure.

- Case: add_two(\[0,1,2]) returns \[2,3,4] with x unchanged; an uncaught checked error invalidates new output; to_host on a different current stream waits on the actual producer, not merely that current stream.

Triage, 2026-11-12: built, its proof to redo. completion.py keeps arguments until a marker and Keeper.quarantine exists (lines 163-212); _returned waits on the producer event (launcher.py 275, 362), so the array is complete at return. The uncaught-error invalidation and the cross-stream to_host cases are unproven, as the triager said. Next proof: Integration cases: add_two of [0,1,2] gives [2,3,4] with the input unchanged; a checked failure, then to_host from a second stream on each device.

### [x] Code and context caches {#launch-binding-cache}
Depends: #device-cache #device-session-cases
Refs: 477, 482, 488

Extend device-cache to separate reusable target-specific compiled artifacts from physical-device loaded modules, streams, allocations and graph bindings.

- Case: Two identical GPUs may reuse eligible code bytes but never one loaded module/context handle; masked ordinal remapping and new discovery generation invalidate runtime bindings.
