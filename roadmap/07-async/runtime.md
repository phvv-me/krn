## [ ] Async graphs and ownership {#runtime}
Gate: Event completion and error delivery contracts agreed.

### [ ] Complete asyncio helpers {#async-api}
Refs: 220, 221

### [ ] Avoid head-of-line blocking {#async-progress}
Refs: 220

### [ ] Measure helper cost {#async-performance}
Refs: 79, 103, 121

### [ ] Async drain ownership {#async-drain-ownership}
Refs: 220, 40

### [ ] Completion and cancellation {#lesson-5-focused-1}
Depends: #async-callbacks #async-cancel #async-threads #async-api
Refs: 220

### [ ] Background policy {#tune-background .research}
Depends: #async-callbacks #async-cancel #async-threads #tune-private-inputs #tune-inflight #tune-promotion
Refs: 422, 423, 419

### [ ] Graph freezing {#tune-graph-capture}
Depends: #execution-model #tune-promotion
Refs: 422, 421, 423
