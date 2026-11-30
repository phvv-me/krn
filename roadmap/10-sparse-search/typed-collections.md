## [ ] Typed collections {#typed-collections}

### [ ] Capacity contract {#collections-capacity}
Depends: #atomic-orders #group-cuda #group-hip #group-sycl #group-metal #group-cpu

### [ ] Hash operations {#collections-hash}
Depends: #collections-capacity

### [ ] Grouped counts {#collections-reduce}
Depends: #collections-hash

### [ ] Approximate sets {#collections-sketches .research}
Depends: #collections-reduce
