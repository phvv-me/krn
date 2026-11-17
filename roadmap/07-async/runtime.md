## [ ] Async graphs and ownership {#runtime}
Gate: Event completion and error delivery contracts agreed.

### [ ] Complete asyncio helpers {#async-api}
Refs: 220, 221

Integrate Event.subscribe, Slots, window, bounded shielded drain and Run.drain_seconds; rewrite the streams example. Provide a short Trio bridge, not a second shipped scheduler. Reject nonpositive slot counts and guarantee a slot becomes reusable only after its associated device event completes.

- zero count
- negative count
- cancelled borrower with work still running
- closed event loop callback
- event failure

Define exactly-once Event.subscribe delivery and thread-safe loop bridging including already-completed and concurrently-completing events.

- subscribe before completion
- subscribe after completion
- completion races registration
- callback exception
- free-threaded Python

### [ ] Avoid head-of-line blocking {#async-progress}
Refs: 220

Independent streams complete independently. Ordered output must not prevent replenishing the sliding window. Specify separate in-flight work and completed-result buffering limits and demonstrate replenishment behind a slow oldest item until the declared backlog bound is reached.

- slow first item and many fast later items
- ordered yields
- completion-order cancellation
- iterator raises
- consumer stops early

Include two independent streams where the second submitted event finishes first; the current FIFO waiter delays it behind the older event.

### [ ] Measure helper cost {#async-performance}
Refs: 79, 103, 121

Retain the existing goals: within 3% of the fake-device sliding-window ideal and below 2 µs added per launch. Measure separately from device compute.

### [ ] Async drain ownership {#async-drain-ownership}
Refs: 220, 40

On timeout or caller cancellation retain launch owners until device completion and expose unfinished work through a recoverable completion handle or runtime ownership registry.

- timeout with active reads
- cancel while draining
- event error
- normal completion
- owner reference survives async-future cancellation

### [ ] Completion and cancellation {#lesson-5-focused-1}
Depends: #async-callbacks #async-cancel #async-threads #async-api
Refs: 220

Publish one focused lesson.

- Input: Two fake-device launches finish in reverse order; cancel a waiting consumer.
- Expected: Ordered delivery preserves input order, both input buffers stay alive through device completion, and capacity is released once. Bound completed-but-undelivered results as well as in-flight work.
- Failure: Cancellation of the Python waiter must not be presented as device cancellation.

### [ ] Background policy {#tune-background .research}
Depends: #async-callbacks #async-cancel #async-threads #tune-private-inputs #tune-inflight #tune-promotion
Refs: 422, 423, 419

Enable optional background tuning only after safe snapshots, leases and cancellation exist, prioritizing application latency and pausing measurement during contention while keeping first-call correctness and repeatable choices stable.

### [ ] Graph freezing {#tune-graph-capture}
Depends: #execution-model #tune-promotion
Refs: 422, 421, 423

Resolve tuning outside graph capture and retain artifact and workspace ownership for the graph’s lifetime, requiring an explicit new graph generation to adopt a different winner.
