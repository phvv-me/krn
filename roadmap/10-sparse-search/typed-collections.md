## [ ] Typed collections {#typed-collections}

### [ ] Capacity contract {#collections-capacity}
Depends: #atomic-orders #group-cuda #group-hip #group-sycl #group-metal #group-cpu
Refs: 403, 48

Define typed fixed-capacity map/set and count operations with explicit overflow, duplicate, sentinel and concurrency behavior rather than claiming arbitrary Python dict semantics.

### [ ] Hash operations {#collections-hash}
Depends: #collections-capacity
Refs: 48

Implement a bounded hash map baseline with a documented probe limit and legal atomic publication, testing collisions, full capacity and concurrent duplicate insertions.

### [ ] Grouped counts {#collections-reduce}
Depends: #collections-hash
Refs: 48, 403, 404

Build group-by counts and unique operations from sorting or bounded hash primitives, checking \[2,2,5] yields counts {2:2,5:1} and declaring output order.

### [ ] Approximate sets {#collections-sketches .research}
Depends: #collections-reduce
Refs: 48

Study Bloom filters and HyperLogLog only after exact collections, with explicit false-positive/error contracts and seed compatibility across targets.
