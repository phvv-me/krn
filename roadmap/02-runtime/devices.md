## [~] krn.devices {#devices}
Gate: CPU alias 0 and GPU aliases 1 onward open physically distinct devices with stable identities on CPU, Metal and CUDA; on silo they are the i9-14900 (CPU backend, avx2), the RTX 5080 and the UHD 770; and the 25 examples that assert a CPU device run without that assertion.
Files: src/krn/devices/ (new package), tests/devices/ (new), src/krn/diagnostics/models.py, src/krn/facts/targets.py, src/krn/facts/peaks.py, src/krn/_internals/compat/requires.py, src/krn/hw/enums.py, src/krn/hw/system.py, src/krn/hw/insights.py, src/krn/hw/devices/*.py, src/krn/profile/ (import renames only), tests/hw/, tests/profile/, tests/facts/, tests/runtime/, src/krn/runtime/api.py, src/krn/runtime/runtime.py, src/krn/runtime/metal.py, src/krn/runtime/cuda_backend.py, src/krn/runtime/cpu.py, src/krn/runtime/host.py, src/krn/errors.py, src/krn/__init__.py, tests/conftest.py, tests/helpers/mirror.py, tests/helpers/gdb_launch.py, tests/_internals/compat/plugin.py, tests/test_public_surface.py, README.md, CHANGELOG.md, examples/ (25 files), ../krn.dev/src/content/docs/language/devices.md, ../krn.dev/src/content/docs/language/launching.md, ../krn.dev/src/content/docs/language/memory.md

### [x] Adapter vocabulary {#device-adapter-rename}
Refs: 7, 8

### [x] NEON CPU target {#device-neon-target}

**Do.** Add a real `neon` row to the CPU target table, so the arm64 hosts (the Mac mini M4 Pro, aarch64 Linux) get a CPU target row for their own CPU instead of a nominal x86 row. This task owns `facts/targets.py` for the whole feature.
**Needs.**
- `CPU.table` in `src/krn/facts/targets.py` (L282-310: rows `avx2` 8 lanes, `avx512` 16, `spr` 16, all with `denormal_flushes=frozenset()`, whose comment records how the flags were measured); the `Target.of` docstring and module header that list the architectures.
- `src/krn/facts/peaks.py` L75-77 (one `None` entry per CPU row) and `src/krn/_internals/compat/requires.py` `CPU_ISA` (L77-82), which `tests/_internals/compat/test_requires.py::test_exactly_the_documented_targets_have_a_requirement_and_each_has_a_summary` requires for every row.

### [~] Device identity {#device-registry .contract}
Refs: 149

#### [~] Local aliases {#device-aliases .contract}
Depends: #device-adapter-rename #device-fallback-identity #device-neon-target
Refs: 149

#### [~] Duplicate adapters {#device-dedup .contract}
Depends: #device-aliases
Refs: 149

#### [~] Selection policy {#device-selection .contract}
Depends: #device-aliases
Refs: 149

### [~] Context identity {#device-cache .contract}
Depends: #device-aliases #device-dedup #device-selection #device-fallback-identity
Refs: 7, 8

### [~] Metal device by registry id {#device-cache-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #device-cache
Refs: 7, 8

### [-] CUDA device by ordinal {#device-cache-cuda}
Depends: #device-cache #tooling-hosts
Refs: 7, 8

### [~] Stream ownership {#device-stream-validation}
Depends: #device-cache #allocator-contract #device-cache-metal #device-cache-cuda
Refs: 7, 8

### [~] Argument access {#device-argument-access .contract}
Depends: #device-cache #allocator-contract #device-cache-metal #device-cache-cuda #device-stream-validation
Refs: 7, 8

### [~] Identity cases {#device-session-cases}
Depends: #device-stream-validation #device-argument-access
Refs: 7, 8, 9

### [-] Fallback identity {#device-fallback-identity .contract}
Depends: #device-adapter-rename
Refs: 7, 8

### [~] Device facts {#device-facts .contract}
Refs: 7, 8

#### [~] Compile facts {#device-static-facts .contract}
Depends: #device-aliases #device-cache #device-cache-metal #device-cache-cuda #device-argument-access
Refs: 7, 8

#### [~] Toolchain key {#device-toolchain-key}
Depends: #device-static-facts
Refs: 7, 8

#### [~] Runtime facts {#device-live-facts .contract}
Depends: #device-aliases #device-cache #device-toolchain-key
Refs: 7, 8

#### [x] Capability failures {#device-capability-errors .contract}
Depends: #device-static-facts #device-live-facts
Refs: 7, 8

### [~] Public device surface {#device-public-surface}
Depends: #device-cache #device-selection #device-stream-validation #device-argument-access #device-static-facts #device-live-facts #device-capability-errors #tooling-hosts #module-runtime #api-exports
Refs: 7, 8

### [-] Portable device examples {#device-example-port}
Depends: #device-public-surface #device-cache-metal #api-client-check #lang-debug-module #lang-vocabulary-example
Refs: 7, 8, 9

### [-] Decided: Neon {#device-decision-neon .decision}

The CPU on arm64 hosts gets a real NEON target row; no nominal avx512. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Aliases {#device-decision-aliases .decision}

Every visible GPU adapter gets an alias even without a backend; using it raises an error naming the missing backend. Ordering: CPU first, then discrete GPUs, then integrated (silo: 0 CPU, 1 RTX 5080, 2 UHD 770). Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [-] Decided: Cpu lesson {#device-decision-cpu-lesson .decision}

11_cpu_backend teaches the CPU backend through `krn.device(0)` with `to_device`/`to_host`; the zero-copy view lesson moves to the runtime docs. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
