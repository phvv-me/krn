## [ ] Distributed execution {#distributed-execution}

### [ ] Large/distributed memory {#cuda-large-memory .research}
Refs: 87, 83, 88

Evaluate virtual memory, extended memory and fabric transport after ownership and multi-device dependencies. Define mapping lifetime, permissions and failures.

### [ ] Distributed attention {#attention-ring}
Depends: #memory-shards #communication-failures #attention-state-contract #serve-partial-attention-merge
Refs: 342, 331, 156, 177

Implement blockwise or ring attention only after communication and buffer-lifetime admission, merging partial states without requiring one heterogeneous kernel binary.

- Uneven and empty shards agree with the single-device reference under the admitted tolerance.
- Measure transfer overlap and topology separately; a failed rank cannot leave peers waiting indefinitely.

### [ ] Distributed contour solves {#ss-distributed-resume .contract}
Depends: #memory-shards #communication-failures #ss-resume
Refs: 137, 138, 139, 140, 141, 142, 70, 220

Distribute the admitted checkpointed contour-node solves across qualified devices, preserving node identity and exactly-once contribution application through lost workers, uneven shards and resumed transport.
