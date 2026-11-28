## [ ] Measured ceilings {#hardware-measurement}

### [ ] Rate definitions {#hw-rate-schema}
Depends: #hw-probe-provenance #bench-workload
Refs: 470

### [ ] Compute ceiling {#hw-rate-gemm}
Depends: #bench-qualified-envelope #hw-rate-schema
Refs: 470

### [ ] Memory ceiling {#hw-rate-memory}
Depends: #hw-memory-probes #bench-qualified-envelope #hw-rate-schema
Refs: 63, 468, 103, 470

### [ ] Model utilization {#hw-rate-model}
Depends: #hw-rate-gemm #hw-rate-memory
Refs: 470

### [ ] Iteration speed {#research-iteration-metric}
Depends: #bench-first-result #bench-build-incremental #bench-maintenance
Refs: 470, 191
