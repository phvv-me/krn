## [ ] Measured ceilings {#hardware-measurement}

### [ ] Rate definitions {#hw-rate-schema}
Depends: #hw-probe-provenance #bench-workload

### [ ] Compute ceiling {#hw-rate-gemm}
Depends: #bench-qualified-envelope #hw-rate-schema

### [ ] Memory ceiling {#hw-rate-memory}
Depends: #hw-memory-probes #bench-qualified-envelope #hw-rate-schema

### [ ] Model utilization {#hw-rate-model}
Depends: #hw-rate-gemm #hw-rate-memory

### [ ] Iteration speed {#research-iteration-metric}
Depends: #bench-first-result #bench-build-incremental #bench-maintenance
