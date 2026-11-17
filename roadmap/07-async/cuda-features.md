## [ ] Backend execution {#cuda-features}

### [ ] Allocation graphs and loading {#cuda-launch}
Refs: 79, 80, 82

Integrate stream-ordered allocation and replay with returned arrays. Lazy loading belongs in cold-start accounting. Reuse the M2 lazy-loading contract rather than reimplementing it in this milestone.

### [ ] Scheduling and isolation {#cuda-scheduling .research}
Refs: 76, 81, 77, 78

Study cluster launch control for irregular work; dependent launch for overlapping producers/consumers; green contexts/locality domains for isolation. Require a measured workload.

#### [ ] Clusters {#scheduling-clusters}
Refs: 76, 81, 77, 78

Study thread-block clusters against a concrete cross-block workload before admitting their synchronization semantics.

#### [ ] Persistent kernels {#scheduling-persistence}
Refs: 76, 81, 77, 78

Study persistent scheduling under bounded resource and cancellation requirements before implementation.

#### [ ] Isolation {#scheduling-isolation}
Refs: 76, 81, 77, 78

Evaluate available execution isolation controls against a specific shared-device workload and report unsupported consumer-device paths.

### [ ] Defer device-side launch {#cuda-dynamic .research}
Refs: 84

First establish whether graphs, persistent kernels or work queues solve the workload.
