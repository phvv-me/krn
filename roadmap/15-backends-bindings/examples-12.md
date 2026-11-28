## [ ] Examples {#examples-12}

### [ ] Backend conformance {#example-12-1}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #hw-amd #hw-intel #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

### [ ] Generation changes {#example-12-2}
Depends: #hw-apple #hw-nvidia #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

### [ ] Framework sharing {#example-12-3}
Depends: #hw-interop #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 179, 105, 242, 243, 40, 9, 253, 35, 191, 190, 194

### [ ] Compiler comparison {#example-12-4}
Depends: #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

### [ ] Portability envelope {#example-12-5}
Depends: #num-config-portable #example-case-contract #bench-qualified-envelope
Refs: 25, 31, 32, 9, 253, 35, 191, 190, 194

### [ ] Rust affine {#example-13-1}
Depends: #bindings-rust #decision-bindings-runtime #example-case-contract #bench-qualified-envelope
Refs: 244, 199, 40, 44, 45, 9, 253, 35, 191, 190, 194

### [ ] JavaScript affine {#example-13-2}
Depends: #bindings-js #decision-bindings-runtime #example-case-contract #bench-qualified-envelope
Refs: 245, 199, 244, 246, 247, 9, 40, 44, 45, 253, 35, 191, 190, 194

### [ ] Foreign lifetime {#example-13-4}
Depends: #bindings-rust #bindings-js #example-case-contract #bench-qualified-envelope
Refs: 40, 44, 45, 244, 245, 199, 246, 247, 9, 253, 35, 191, 190, 194

### [ ] Binding parity {#example-13-5}
Depends: #bindings-rust #bindings-js #example-case-contract #bench-qualified-envelope
Refs: 40, 44, 45, 9, 253, 35, 191, 190, 194
