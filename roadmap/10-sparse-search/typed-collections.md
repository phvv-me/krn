## [ ] Typed collections {#typed-collections}

### [ ] Capacity contract {#collections-capacity}
Depends: #atomic-orders #group-cuda #group-hip #group-sycl #group-metal #group-cpu
Refs: 403, 48

### [ ] Hash operations {#collections-hash}
Depends: #collections-capacity
Refs: 48

### [ ] Grouped counts {#collections-reduce}
Depends: #collections-hash
Refs: 48, 403, 404

### [ ] Approximate sets {#collections-sketches .research}
Depends: #collections-reduce
Refs: 48
