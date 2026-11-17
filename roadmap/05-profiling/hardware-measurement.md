## [ ] Measured ceilings {#hardware-measurement}

### [ ] Rate definitions {#hw-rate-schema}
Depends: #hw-probe-provenance #bench-workload
Refs: 470

Store theoretical peaks, sustained microbenchmark rates and useful application rates separately with operand, accumulator, output, dense or sparse mode, operation count, clock and unit provenance.

### [ ] Compute ceiling {#hw-rate-gemm}
Depends: #bench-qualified-envelope #hw-rate-schema
Refs: 470

Measure admitted GEMM modes with shape and alignment sweeps and a fixed budget, counting a multiply-add as two FLOPs and reporting quantization, copies and warmup separately from kernel execution.

### [ ] Memory ceiling {#hw-rate-memory}
Depends: #hw-memory-probes #bench-qualified-envelope #hw-rate-schema
Refs: 63, 468, 103, 470

Measure cache-hot and streaming read, write and copy bandwidth separately for each admitted memory path, counting physical versus useful bytes and page migration explicitly.

### [ ] Model utilization {#hw-rate-model}
Depends: #hw-rate-gemm #hw-rate-memory
Refs: 470

Report useful model work and executed work against a matching precision and sparsity peak, including recomputation and conversion costs rather than inferring physical core utilization from an FP4-to-FP16 throughput ratio.

### [ ] Iteration speed {#research-iteration-metric}
Depends: #bench-first-result #bench-build-incremental #bench-maintenance
Refs: 470, 191

Measure edit-to-correct-result and first-result time for one kernel change, one dtype change and one callback specialization, including failed attempts and cache misses beside steady runtime.
