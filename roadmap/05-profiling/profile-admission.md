## [ ] Measurement admission {#profile-admission}
Gate: Qualify the actual provider used by a benchmark; missing AMD or Intel counters do not invalidate a separately admitted CPU or NVIDIA measurement.

### [ ] Provider receipt {#profile-provider-admission}
Depends: #profile-events #profile-overhead #bench-sync #bench-warm
Evidence: Selected provider qualification receipt matching device, driver, runtime, clock, synchronization and instrumentation identity; CPU evidence cannot qualify a GPU provider.

### [ ] Earlier examples {#profile-early-examples .benchmark}
Depends: #review-m-language #review-m-primitives #profile-provider-admission

### [ ] Benchmark envelope {#bench-qualified-envelope}
Depends: #bench-semantic-admission #profile-provider-admission
Evidence: Passing numerical contract and workload receipt. Selected provider admission receipt for the actual measured target; instrumentation and uninstrumented timing recorded separately.
