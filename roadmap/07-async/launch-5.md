## [ ] Device pipelines {#launch-5}

### [ ] Explicit device transfers {#launch-device-pipeline}
Depends: #launch-stream-owner #launch-result-readiness
Refs: 485, 152, 478

Compose per-device launches through explicit copies and completion edges while retaining storage through asynchronous cancellation.

- Case: CPU→eligible iGPU→NVIDIA workflow uses separate compiled launches; missing hardware is unverified, and shared/unified memory alone never proves coherence or order.
