## [ ] Examples {#examples-12}

### [ ] Backend conformance {#example-12-1}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #hw-amd #hw-intel #example-case-contract #bench-qualified-envelope

### [ ] Generation changes {#example-12-2}
Depends: #hw-apple #hw-nvidia #example-case-contract #bench-qualified-envelope

### [ ] Framework sharing {#example-12-3}
Depends: #hw-interop #example-case-contract #bench-qualified-envelope

### [ ] Compiler comparison {#example-12-4}
Depends: #example-case-contract #bench-qualified-envelope

### [ ] Portability envelope {#example-12-5}
Depends: #num-config-portable #example-case-contract #bench-qualified-envelope

### [ ] Rust affine {#example-13-1}
Depends: #bindings-rust #decision-bindings-runtime #example-case-contract #bench-qualified-envelope

### [ ] JavaScript affine {#example-13-2}
Depends: #bindings-js #decision-bindings-runtime #example-case-contract #bench-qualified-envelope

### [ ] Foreign lifetime {#example-13-4}
Depends: #bindings-rust #bindings-js #example-case-contract #bench-qualified-envelope

### [ ] Binding parity {#example-13-5}
Depends: #bindings-rust #bindings-js #example-case-contract #bench-qualified-envelope
