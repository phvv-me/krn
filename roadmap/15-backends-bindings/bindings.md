## [ ] Language bindings {#bindings}

### [x] Python first {#bindings-order .decision}

### [ ] Runtime boundary {#bindings-abi}
Depends: #decision-bindings-runtime #bindings-host-boundary

### [ ] Rust package {#bindings-rust}
Depends: #bindings-abi

### [ ] JavaScript package {#bindings-js}
Depends: #bindings-abi

### [ ] Browser scope {#bindings-browser .research}

### [x] Binding runtime {#decision-bindings-runtime .decision}

### [ ] Host runtime choice {#bindings-host-boundary .research}
