## [ ] Language bindings {#bindings}

### [x] Python first {#bindings-order .decision}
Refs: 40, 44, 45

Develop Python first and reuse its compiler/runtime from later Rust and JavaScript packages where practical.

### [ ] Runtime boundary {#bindings-abi}
Depends: #decision-bindings-runtime #bindings-host-boundary
Refs: 244, 245, 199

Specify version negotiation, fixed-width shapes and strides, device handles, ownership, errors and asynchronous completion for the accepted shared-runtime boundary. Preserve nested exception groups, multiplicities, lost diagnostics, source and lane identity, host cancellation category and invalid returned outputs in the normalized foreign error envelope.

### [ ] Rust package {#bindings-rust}
Depends: #bindings-abi
Refs: 244, 199

Expose the accepted runtime through the krn crate with explicit Send/Sync, panic boundaries and buffer retention until device completion.

### [ ] JavaScript package {#bindings-js}
Depends: #bindings-abi
Refs: 245, 199

Expose the accepted runtime through the krn npm package with typed-buffer ownership, Promise completion, worker teardown and explicit asynchronous disposal.

### [ ] Browser scope {#bindings-browser .research}
Refs: 244, 245, 199, 246, 247

Evaluate WebGPU and browser sandbox constraints separately before claiming browser execution. Keep browser WebGPU a separate decision; Node native CUDA/Metal access does not imply browser support.

### [x] Binding runtime {#decision-bindings-runtime .decision}
Refs: 244, 245

Let the first Rust and Node kernel bindings reuse the Python compiler/runtime, while keeping independent host-only starter utilities usable without Python and deferring a standalone runtime to measured need.

### [ ] Host runtime choice {#bindings-host-boundary .research}
Refs: 244, 245, 220

Compare an embedded Python interpreter with an explicit worker-process boundary using one affine launch, cancellation and teardown, then record interpreter ownership, installation closure and the selected bounded ABI before implementing language wrappers.
