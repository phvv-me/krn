## [ ] Metrics: work, peaks, meters and speed of light {#metrics}

Approved by the owner on 2026-11-08 21:30: configurable, with XLA- and ncu-style defaults. Design notes: AIZK "compiler-derived work", "peak tables", "pipe-keyed peaks addendum", "krn design, 2026-11-09: krn.profile.bench".

Defaults: an FMA counts 2 FLOPs; transcendentals count 0 FLOPs with their own SFU counter; base units; gross energy as the headline with net beside it; sustained ceilings with the spec beside; the theoretical MFU denominator; calibration on first profile; issue-group threshold 0.5; accessors raise PeakUnknown and reports show unknown cells.

### [ ] WorkModel {#work-model}
**Do.** A compiler pass that counts operations and bytes per class from the IR, in three tiers (algorithmic, program, executed), exact or bounded. **Check.** Counts for saxpy, softmax and GEMM against closed forms.

### [ ] Peak tables {#peak-tables}
**Do.** Rates keyed (device, pipe, OpClass, Dtype), each with provenance (SPEC, DERIVED, MEASURED; THEORETICAL or SUSTAINED); calibration and pair tests on first profile; Unknown cells and PeakUnknown. Seed: M4 Pro fp32 FMA 6.08 TFLOP/s, copy 225 GB/s.

### [ ] Meters and Session {#telemetry-meters}
**Do.** ABCs `Timer`, `EnergyMeter`, `ThermalSensor`, `MemoryMeter`, `CounterSource` returning `Unavailable` when absent, with NVML and IOReport implementations, held by one `Session`.

### [ ] SOL and derived metrics {#sol-metrics}
**Do.** Speed of light as the headline (T_floor / T_dev over issue groups and memory spaces), per-class MFU and HFU, goodput, energy, temperature, memory, roofline bound, predicted against measured. Depends: #work-model, #peak-tables, #telemetry-meters.
