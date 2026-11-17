## [ ] Examples {#examples-12}

### [ ] Backend conformance {#example-12-1}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #hw-amd #hw-intel #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

Replay the same typed arithmetic and primitive suite on newly admitted AMD and Intel targets.

**Cases.** Publish execution evidence separately from generation, compilation and explained refusal.

- Input: Typed integer vectors \[-2,0,3] and \[1,2,4], then separate precision/atomic cases admitted by the capability manifest.
- Expected: Addition result \[-1,2,7] on each executed target; unavailable hardware records unverified/blocked, and unsupported operations produce their documented refusal.
- Retain: One row per target and case with discovery, compile, execution and numerical outcomes; never convert compilation into execution evidence.

**Guide.** Publish a self-contained planned guide at [guides/backend-qualification/#example-1](https://krn.dev/guides/backend-qualification/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Generation changes {#example-12-2}
Depends: #hw-apple #hw-nvidia #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

Compare the same kernel across available NVIDIA generations and, once the Apple GPU backend (Mojo) returns, Apple generations.

**Cases.** Record architecture-specific lowering, numerical differences and explicit guarantee envelopes.

- Input: The same exact integer fixture plus a cancellation-sensitive floating reduction on two admitted generations.
- Expected: Exact fixture agrees; native floating outputs are recorded against accuracy policy rather than assumed bitwise identical; instruction differences are identified from actual generated code.
- Retain: Paired target receipts and compact differences report; missing a second owned generation is a clear unmet dependency.

**Guide.** Publish a self-contained planned guide at [guides/backend-qualification/#example-2](https://krn.dev/guides/backend-qualification/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Framework sharing {#example-12-3}
Depends: #hw-interop #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 179, 105, 242, 243, 40, 9, 253, 35, 191, 190, 194

Exchange buffers with PyTorch and MLX using supported zero-copy protocols.

**Cases.** Verify framework buffer exchange across admitted providers with exact device identity, layouts, ownership and completion; provider collective and rank-failure acceptance remains in the separate communication qualification tasks. Keep DLPack producer/deleter/stream lifetime and cross-vendor communication as separate contracts; zero-copy interchange is not remote GPU memory.

- Input: A framework array \[1,2,3] exported through its admitted interchange protocol and a writable krn operation adding one, plus a read-only alias case.
- Expected: After the required completion handoff, the owner sees \[2,3,4] without an advertised copy; read-only mutation is refused; dropping the producer early does not free storage before completion.
- Retain: Device/stream/ownership trace and allocator or pointer-sharing evidence appropriate to the protocol; no unsupported cross-device zero-copy claim.

**Guide.** Publish a self-contained planned guide at [guides/backend-qualification/#example-3](https://krn.dev/guides/backend-qualification/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Compiler comparison {#example-12-4}
Depends: #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

Compile one fixed frontend kernel through two admitted lowering strategies.

**Cases.** Compare semantics, compile time, generated code and uninstrumented performance without moving the numerical contract.

- Input: One fixed frontend reduction or affine kernel, same input, layout and numerical contract, through two admitted lowering strategies.
- Expected: Both satisfy the contract; a strategy unable to preserve it refuses instead of relaxing precision. Cache keys differ where compiler identity changes.
- Retain: Source and IR identities, cold/cached compile times, generated-code summary and uninstrumented execution distributions.

**Guide.** Publish a self-contained planned guide at [guides/backend-qualification/#example-4](https://krn.dev/guides/backend-qualification/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Portability envelope {#example-12-5}
Depends: #num-config-portable #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

Replay portable-subset reductions across all admitted target and compiler combinations.

**Cases.** Reject unsupported cases and report failures or untested cells rather than extrapolating universal equality.

- Input: A finite reduction suite containing exact small integers, cancellation, signed zero and admitted subnormal boundaries.
- Expected: Each portable-subset case matches a canonical bit result derived before backend execution; unsupported dtype/shape/target combinations are explicit refusals, not dropped rows.
- Retain: Case-by-target bitwise outcome matrix with the exact admitted envelope; finite observed agreement is not proof outside that envelope.

**Guide.** Publish a self-contained planned guide at [guides/backend-qualification/#example-5](https://krn.dev/guides/backend-qualification/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Rust affine {#example-13-1}
Depends: #bindings-rust #decision-bindings-runtime #example-case-contract #bench-qualified-envelope
Refs: 244, 199, 40, 44, 45, 9, 253, 35, 191, 190, 194

Call a typed returned-array affine kernel from the krn Rust crate.

**Build.** Call a typed returned-array affine kernel through the krn Rust crate using the accepted runtime dependency contract.

**Cases.** Compare Python results and verify ownership on success and error.

- Input: Python and Rust call the same admitted affine kernel y=2\*x+1 with x=\[0,1,-2].
- Expected: Both return \[1,3,-3] with equal documented dtype/device/shape; invalid shape produces a typed Rust error preserving the kernel diagnostic.
- Retain: A runnable Cargo example plus source, runtime dependency and result receipt; package name krn.

**Guide.** Publish a self-contained planned guide at [guides/language-bindings/#example-1](https://krn.dev/guides/language-bindings/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] JavaScript affine {#example-13-2}
Depends: #bindings-js #decision-bindings-runtime #example-case-contract #bench-qualified-envelope
Refs: 245, 199, 244, 246, 247, 9, 40, 44, 45, 253, 35, 191, 190, 194

Call the same kernel from krn.js in Node with Promise completion.

**Build.** Call the same affine kernel through the krn npm package in Node and await Promise completion before accessing output.

**Cases.** Check typed-buffer offsets, asynchronous failure and deterministic cleanup. Use the package name krn; specify Node versions, external-buffer lifetime, detached ArrayBuffers, worker-thread teardown and explicit async disposal; GC finalization alone cannot guarantee prompt cleanup.

- Input: The krn npm package receives a typed-array view with a nonzero byte offset containing \[0,1,-2].
- Expected: After Promise completion it returns \[1,3,-3], ignores sentinel storage outside the view, and rejects a detached/incompatible buffer according to the accepted ownership contract.
- Retain: A runnable Node example with explicit runtime requirement and cleanup behavior; krn.js remains only the repository directory name.

**Guide.** Publish a self-contained planned guide at [guides/language-bindings/#example-2](https://krn.dev/guides/language-bindings/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

(delete)

### [ ] Foreign lifetime {#example-13-4}
Depends: #bindings-rust #bindings-js #example-case-contract #bench-qualified-envelope
Refs: 40, 44, 45, 244, 245, 199, 246, 247, 9, 253, 35, 191, 190, 194

Release host references while a foreign-language launch is in flight.

**Cases.** Retain storage until completion and detect cancelled or failed execution without double free. Specify Send/Sync guarantees, panic/unwind boundaries, storage retention until device completion and cancellation versus completion.

- Input: Launch with temporary host handles, release application references, then cancel or drop the awaiting wrapper while device work is still pending.
- Expected: Storage remains retained until device completion; wrapper cancellation does not imply device cancellation; one final release occurs without double free or use-after-free.
- Retain: Instrumented ownership-event trace and post-completion allocation accounting; implementation may use different language-specific mechanisms.

**Guide.** Publish a self-contained planned guide at [guides/language-bindings/#example-4](https://krn.dev/guides/language-bindings/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** Measure foreign storage lifetime overhead against a matched positive control after its success and deliberate failure cases pass, recording completion and resource behavior without optimizing away the checks or demanding arithmetic throughput from a failed computation.

### [ ] Binding parity {#example-13-5}
Depends: #bindings-rust #bindings-js #example-case-contract #bench-qualified-envelope
Refs: 40, 44, 45, 9, 253, 35, 191, 190, 194

Run common type, shape and failure fixtures through Python, Rust and JavaScript.

**Cases.** Compare documented semantics and capability errors without requiring identical host exception classes.

- Input: The same affine success, zero-length input, invalid dtype and unsupported-target cases in Python, Rust and Node.
- Expected: Values and documented failure categories match while Python exceptions, Rust Result and JavaScript rejection remain idiomatic; source/target diagnostics survive translation.
- Retain: One normalized conformance summary with original language-specific errors retained in the lake.

Verify a bare singleton, coalesced multiple failures, diagnostics loss, cancelled waiter and worker shutdown without dropping error metadata or releasing in-flight storage.

**Guide.** Publish a self-contained planned guide at [guides/language-bindings/#example-5](https://krn.dev/guides/language-bindings/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.
