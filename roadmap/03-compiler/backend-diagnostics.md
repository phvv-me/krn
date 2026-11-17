## [~] Backend diagnostics {#backend-diagnostics}

### [~] Core memory and groups {#cuda-core}
Refs: 63, 24, 74, 73, 75

Implement common semantics through memory, groups and atomics before tuning.

State, 2026-11-13: memory, groups and atomics lower through the NVVM route and ran on three cards in round 15.

### [~] Driver adapters and errors {#cuda-adapters}
Refs: 89, 90

Feature-probe CUDA diagnostic APIs and preserve original status and source mapping when APIs are absent, callbacks fail or buffers truncate, independently of device exception records.

Triage, 2026-11-12: built, its proof to redo. _internals/driver/log.py probes cuLogsDumpToMemory with hasattr and reports UNAVAILABLE, FAILED or TRUNCATED with detail (lines 40-54); _internals/driver/errors.py CUDAError keeps status, call and log state (lines 19-36). No example reads a driver log state, and the absent and truncated states cann…. Next proof: A card example (pedro-cvlab or silo) that makes the driver fail one launch (for example a shared-memory request over the limit) and prints the CUDAError status, call and log state. The absent and tru….
