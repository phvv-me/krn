## [ ] Metrics: work, peaks, meters and speed of light {#metrics}

Approved by the owner on 2026-11-08 21:30: configurable, with XLA- and ncu-style defaults. Design notes: AIZK "compiler-derived work", "peak tables", "pipe-keyed peaks addendum", "krn design, 2026-11-09: krn.profile.bench".

### [ ] WorkModel {#work-model}
**Do.** A compiler pass that counts operations and bytes per class from the IR, in three tiers (algorithmic, program, executed), exact or bounded. **Check.** Counts for saxpy, softmax and GEMM against closed forms.

### [ ] Peak tables {#peak-tables}
**Do.** Rates keyed (device, pipe, OpClass, Dtype), each with provenance (SPEC, DERIVED, MEASURED; THEORETICAL or SUSTAINED); calibration and pair tests on first profile; Unknown cells and PeakUnknown. Seed: M4 Pro fp32 FMA 6.08 TFLOP/s, copy 225 GB/s.

### [ ] Meters and Session {#telemetry-meters}
**Do.** ABCs `Timer`, `EnergyMeter`, `ThermalSensor`, `MemoryMeter`, `CounterSource` returning `Unavailable` when absent, with NVML and IOReport implementations, held by one `Session`.

### [ ] SOL and derived metrics {#sol-metrics}
**Do.** Speed of light as the headline (T_floor / T_dev over issue groups and memory spaces), per-class MFU and HFU, goodput, energy, temperature, memory, roofline bound, predicted against measured. Depends: #work-model, #peak-tables, #telemetry-meters.
**State, December 9** (owner: "We should measure SOL for each device to understand how much is left worth pursuing").
A first, coarse form runs from the board rows: `tests/hardware/peaks_probe.py` measures a device's sustained ceilings
through its vendor libraries (a 1 GiB copy, and the 8,192-square product in float32, TF32, float16 and bfloat16,
best of five rounds), written to `evidence/peaks/<host>/peaks.json`; [`anatomy/sol.sql`](anatomy/sol.sql) divides
each krn cell's floor time (bytes over that copy rate or work over the type's product rate, the larger) by its
measured time, beside the best competitor's share, for every machine with peaks. It replaces `roofline.sql`'s
hand-typed GH200 numbers. The M4 Pro: 230.6 GB/s, 5.4 TFLOP/s float32 and 5.6 in both half types (torch on MPS).
The floor is the coarse one, two pipes (the copy and the type's product), not yet the issue groups above; a cell far
below it with a competitor near it is a krn gap, and one where every language sits low is the problem's own floor
(its work model, #work-model).

