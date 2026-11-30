## [ ] Async graphs and ownership {#runtime}
Gate: Event completion and error delivery contracts agreed.

### [ ] Complete asyncio helpers {#async-api}

### [ ] Avoid head-of-line blocking {#async-progress}

### [ ] Measure helper cost {#async-performance}

### [ ] Async drain ownership {#async-drain-ownership}

### [ ] Completion and cancellation {#lesson-5-focused-1}
Depends: #async-callbacks #async-cancel #async-threads #async-api

### [ ] Background policy {#tune-background .research}
Depends: #async-callbacks #async-cancel #async-threads #tune-private-inputs #tune-inflight #tune-promotion

### [ ] Graph freezing {#tune-graph-capture}
Depends: #execution-model #tune-promotion
