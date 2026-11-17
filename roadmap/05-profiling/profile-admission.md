## [ ] Measurement admission {#profile-admission}
Gate: Qualify the actual provider used by a benchmark; missing AMD or Intel counters do not invalidate a separately admitted CPU or NVIDIA measurement.

### [ ] Provider receipt {#profile-provider-admission}
Depends: #profile-events #profile-overhead #bench-sync #bench-warm
Refs: 106, 107, 109, 119, 120, 39
Evidence: Selected provider qualification receipt matching device, driver, runtime, clock, synchronization and instrumentation identity; CPU evidence cannot qualify a GPU provider.

Implement a receipt admission check that requires timer semantics, event loss, overhead, synchronization and counter availability evidence from the selected provider on the exact device and toolchain, rejecting a CPU receipt for a GPU claim and marking unsupported metrics unavailable rather than zero.

### [ ] Earlier examples {#profile-early-examples .benchmark}
Depends: #review-m-language #review-m-primitives #profile-provider-admission
Refs: 35, 191, 190, 194

Profile selected M1 and M2 examples after their existing correctness receipts and the measurement provider are admitted, leaving their earlier correctness milestones independent of M3.

### [ ] Benchmark envelope {#bench-qualified-envelope}
Depends: #bench-semantic-admission #profile-provider-admission
Refs: 35, 191, 190, 194
Evidence: Passing numerical contract and workload receipt. Selected provider admission receipt for the actual measured target; instrumentation and uninstrumented timing recorded separately.

Require semantic equivalence and provider-specific measurement admission before paired performance claims, preserving source, compiler, arithmetic, shapes, workspace, timer/counter scope, sample distribution and stop reason.
