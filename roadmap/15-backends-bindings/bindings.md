## [ ] Language bindings {#bindings}

### [x] Python first {#bindings-order .decision}
Refs: 40, 44, 45

### [ ] Runtime boundary {#bindings-abi}
Depends: #decision-bindings-runtime #bindings-host-boundary
Refs: 244, 245, 199

### [ ] Rust package {#bindings-rust}
Depends: #bindings-abi
Refs: 244, 199

### [ ] JavaScript package {#bindings-js}
Depends: #bindings-abi
Refs: 245, 199

### [ ] Browser scope {#bindings-browser .research}
Refs: 244, 245, 199, 246, 247

### [x] Binding runtime {#decision-bindings-runtime .decision}
Refs: 244, 245

### [ ] Host runtime choice {#bindings-host-boundary .research}
Refs: 244, 245, 220
