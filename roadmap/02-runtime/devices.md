## [~] krn.devices {#devices}
Gate: CPU alias 0 and GPU aliases 1 onward open physically distinct devices with stable identities on CPU, Metal and CUDA; on silo they are the i9-14900 (CPU backend, avx2), the RTX 5080 and the UHD 770; and the 25 examples that assert a CPU device run without that assertion.
Files: src/krn/devices/ (new package), tests/devices/ (new), src/krn/diagnostics/models.py, src/krn/facts/targets.py, src/krn/facts/peaks.py, src/krn/_internals/compat/requires.py, src/krn/hw/enums.py, src/krn/hw/system.py, src/krn/hw/insights.py, src/krn/hw/devices/*.py, src/krn/profile/ (import renames only), tests/hw/, tests/profile/, tests/facts/, tests/runtime/, src/krn/runtime/api.py, src/krn/runtime/runtime.py, src/krn/runtime/metal.py, src/krn/runtime/cuda_backend.py, src/krn/runtime/cpu.py, src/krn/runtime/host.py, src/krn/errors.py, src/krn/__init__.py, tests/conftest.py, tests/helpers/mirror.py, tests/helpers/gdb_launch.py, tests/_internals/compat/plugin.py, tests/test_public_surface.py, README.md, CHANGELOG.md, examples/ (25 files), ../krn.dev/src/content/docs/language/devices.md, ../krn.dev/src/content/docs/language/launching.md, ../krn.dev/src/content/docs/language/memory.md
Refs: 7, 8, 9, 149

Feature summary: When this feature is done, the package `krn.devices` holds a frozen, process-local discovery session in which the host CPU is alias 0 and every visible GPU adapter is alias 1 onward, discrete before integrated, each with a persistable `DeviceIdentity` (UUID, PCI address, Metal registry id, or an explicitly weak fallback) kept apart from its architecture and its runtime ordinal. `krn.device(k)` returns the one runtime `Device` of that physical identity and discovery generation, so two identical GPUs stay two devices; an adapter without a krn backend (an Apple GPU until the Mojo backend, an Intel GPU until the llvmlite SPIR-V backend, an AMD GPU until the hip-python backend) keeps its alias, and a kernel launch on it is refused with an error that names the planned backend and `krn.configure(backend="emulator")`. Runtime contexts, streams, program caches and evidence are keyed by the identity, placement follows launch selection, device scope, unique resident input, then startup default, and a stream or argument memory of another device is refused before submission without a hidden copy. Compile-time facts are frozen and fingerprinted with the toolchain, live readings are timestamped and never cached, arm64 hosts have a real `neon` CPU target, and the examples stop asserting a device class.

Build order. Every pair of tasks that write the same file is ordered by an explicit `Depends:`. Two roots are independent and parallel: #device-adapter-rename (hw/, profile/) and #device-neon-target (facts/targets.py). Then #device-fallback-identity, #device-aliases, and in parallel #device-dedup (hw/system.py, hw/devices/base.py, session.py) and #device-selection (placement.py). Then #device-cache, and in parallel #device-cache-metal (metal.py) and #device-cache-cuda (cuda_backend.py). Then one chain, because all of them write `runtime/api.py`, `runtime.py`, `metal.py`, `cuda_backend.py`, `devices/access.py` or `devices/facts.py`: #device-stream-validation, #device-argument-access, #device-static-facts, #device-toolchain-key, #device-live-facts, #device-capability-errors, #device-public-surface, #device-example-port. #device-session-cases needs only the stream and access tasks and writes tests and `plugin.py`, so it runs beside the facts tasks. Two dependencies come from outside the feature: #device-stream-validation and #device-argument-access also wait on #allocator-contract (roadmap/02-runtime/allocation-contracts.md, open, itself waiting on #device-aliases, #device-dedup and #device-selection), and the silo steps of #device-cache-cuda and #device-public-surface wait on #tooling-hosts (silo synced as a job host). The test package `tests/devices/` is created by #device-fallback-identity, extended by #device-aliases, and each later task adds its own `test_*.py`. Hot spots: `runtime/api.py` is touched only by #device-cache, #device-stream-validation, #device-static-facts, #device-toolchain-key (`Device.toolchain`, `Device.fingerprint`) and #device-live-facts; `src/krn/__init__.py` once, by #device-public-surface; `facts/targets.py` once, by #device-neon-target; `compiler/ir.py`, `compiler/capture.py` and `compiler/emit.py` not at all.

### [x] Adapter vocabulary {#device-adapter-rename}
Refs: 7, 8

**Do.** Rename the hardware probe records of `krn.hw` from `Device` to `Adapter`, the plan's own word for a discovered physical device, so `Device` names only the runtime handle that launches kernels. No behavior changes.
**Needs.**
- `src/krn/hw/devices/base.py`: `Device` (L113), `ReadingDevice` (L244), `same_device` (L227), `Probe[D: Device]` (L276). Subclasses `AMDDevice` (amd.py:69), `AppleDevice` (apple.py:38), `IntelDevice` (intel.py:19), `NvidiaDevice` (nvidia.py:193). `GenericGPU` (generic.py:73) keeps its name.
- `System.devices`, `System.visible_devices` and `System.device` in `src/krn/hw/system.py`; importers in `src/krn/hw/insights.py`, `src/krn/hw/devices/__init__.py`, `src/krn/diagnostics/models.py` (L5 `from krn.hw.devices import Device`, L21 `target: Device`) and `src/krn/profile/` (`profiler.py:17`, `bottleneck/core.py:13`, `health/core.py:3`, `studies/study.py:8`, `studies/stages.py:4`, `studies/dispatch.py:3`, `recording/sampler.py:10`, `providers/intel/igpu.py:18`); tests under `tests/hw` and `tests/profile`.
- Proposed names: `Adapter`, `ReadingAdapter`, `AMDAdapter`, `AppleAdapter`, `IntelAdapter`, `NvidiaAdapter`, `same_adapter`, `Probe[A: Adapter]`, `System.adapters`, `System.visible_adapters`, `System.adapter(index_or_uuid)` (same behavior until #device-aliases changes it). `DeviceKind`, `DeviceLimits`, `DeviceMemory` keep their names because they describe facts of any device.
**Deliver.** The renames across source and tests, made with the Edit tool and no compatibility aliases. A docstring on `Adapter.index`: "the probe's own enumeration number, not a session alias".
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/hw krn/krn.py/tests/profile -q -p no:cacheprovider` passes with the same number of tests as before the change. `rg -nw 'ReadingDevice|NvidiaDevice|AppleDevice|AMDDevice|IntelDevice|same_device' krn/krn.py/src krn/krn.py/tests` prints nothing, and so does `rg -nP '(devices(\.base)?|\.base) import[^\n]*\bDevice\b' krn/krn.py/src krn/krn.py/tests` (11 hits today), which catches the bare `Device` imports including `diagnostics/models.py` and `hw/devices/__init__.py`. Failure case: `mb run --env krn python -c "from krn.hw.devices.base import Device"` raises `ImportError`.

### [x] NEON CPU target {#device-neon-target}

**Do.** Add a real `neon` row to the CPU target table, so the arm64 hosts (the Mac mini M4 Pro, aarch64 Linux) get a CPU target row for their own CPU instead of a nominal x86 row. This task owns `facts/targets.py` for the whole feature.
**Needs.**
- `CPU.table` in `src/krn/facts/targets.py` (L282-310: rows `avx2` 8 lanes, `avx512` 16, `spr` 16, all with `denormal_flushes=frozenset()`, whose comment records how the flags were measured); the `Target.of` docstring and module header that list the architectures.
- `src/krn/facts/peaks.py` L75-77 (one `None` entry per CPU row) and `src/krn/_internals/compat/requires.py` `CPU_ISA` (L77-82), which `tests/_internals/compat/test_requires.py::test_exactly_the_documented_targets_have_a_requirement_and_each_has_a_summary` requires for every row.
- `tests/compiler/test_denormals.py::test_the_flush_data_of_every_row_is_the_measured_one` (every CPU row holds denormals).
- Evidence that the CPU backend needs nothing else: `CPUDevice(replace(CPU.of("avx512"), arch="neon", warp_size=4))` ran a saxpy correctly on the Mac, and the llvmlite CPU backend will compile for the LLVM host CPU.
**Deliver.**
- Proposed row: `"neon": cls("neon", 4, 32 * 1024, base, scalar, _fmt(_F.F32, _F.F64), denormal_flushes=frozenset())`, four float32 lanes of a 128-bit vector, storage as `avx2`; F16 and BF16 stay out until the llvmlite CPU backend emits them.
- `"neon": None` in `peaks.py`; `CPU_ISA["neon"] = Requires(cpu="NEON (Advanced SIMD)", source=<Arm intrinsics reference URL>)`; the docstring lists.
- `tests/facts/test_cpu_targets.py`.
- The selection of this row for arm64 hosts is #device-aliases, which changes `System.target`; this task adds no host detection.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/facts/test_cpu_targets.py krn/krn.py/tests/_internals/compat/test_requires.py krn/krn.py/tests/compiler/test_denormals.py -q -p no:cacheprovider`. Expected: `Target.of("neon")` is a `CPU` with `warp_size == 4`, `vendor == "cpu"` and no tensor-core feature. On the Mac, `mb run --env krn env KRN_TARGET=neon python krn/krn.py/examples/working/contracts/arrays/12_square_root.py` exits 0 and prints the same two result lines as with `KRN_TARGET=apple_m4`. Failure case: `Target.of("neon2")` raises `KeyError` whose message lists `neon` among the known targets.

Triage, 2026-11-12: partly built. Missing: an executed run that selects the neon row (no CPU device exists); the Check's named unit tests are barred by rule 28.

Verdict, 2026-11-13: Verified 2026-11-13 by two readers and the manager: a `neon` CPU row exists with warp_size 1 (a CPU warp is one lane; the four float32 lanes are the vector width), vendor cpu, no tensor-core feature, and example 105 gives the same two result lines under KRN_TARGET=neon and KRN_TARGET=apple_m4. The proposed row above (warp 4, `frozenset()` flushes) is superseded by the row in facts/targets.py; the Check paths `tests/facts/...` do not exist and tests/ holds only examples, integration and properties. Accepted.

### [~] Device identity {#device-registry .contract}
Refs: 149

**Do.** Expose CPU alias 0 and visible GPU aliases 1+ within a frozen process-local discovery session while retaining stable physical identity separately from architecture and vendor ordinal. This task owns the design record below and is accepted when its three subtasks are and the end-to-end alias tests pass.
**Needs.** The design record, which resolves the three conflicts between the plan and the code:
- **Alias numbering.** The plan wins over `System.device(0)`. Today `System.device(index_or_uuid)` (system.py L215) matches the probe-local `Device.index`, so `0` is the first GPU of whichever probe answered and collides across vendors (NVML index 0 and Metal index 0 give "2 matches"). The integer alias now belongs to `DeviceSession`: 0 is the host CPU, 1 onward are the visible GPU adapters, discrete before integrated. `System.adapter(...)` keeps only the UUID lookup. `tests/hw/test_system.py` L50 and L73-75 move to the session API.
- **Two classes named `Device`.** The runtime `krn.runtime.api.Device` (streams, launchers, `to_device`; `host.Device.current()` appears in nearly every example and most tests) keeps the name and is what `krn.device(k)` returns. The hardware record `krn.hw.devices.base.Device` becomes `Adapter` (#device-adapter-rename). A runtime `Device` carries its `DeviceEntry`, whose `adapter` is the hardware record.
- **`krn.devices` versus `krn.host`.** `krn.devices` becomes a real public package, `src/krn/devices/`, holding identity, session, placement, access and facts as data with no backend import. `krn.host` (`runtime/host.py`) stays the grouped namespace of execution types and re-exports `Device`; the function `device(selector)` lives in `runtime/api.py` because it opens a backend, and is exported from the root as `krn.device`. Layering: `krn.hw` then `krn.devices` then `krn.runtime.api` then `krn.runtime.host`, with no cycle.
- Proposed value types follow AGENTS.md: `@dataclass(frozen=True, kw_only=True)`, `__post_init__` for invariants, `functools.cached_property` for derived facts, no pydantic, no `NamedTuple`, errors derived from `krn.hw.exceptions.HardwareError`. The APIs are experimental, so names stay short.
**Deliver.** Nothing of its own: the files are written by the subtasks and tasks that own them. `tests/devices/__init__.py` and `tests/devices/conftest.py` (re-exporting `inventory` and `cuda_devices` from `tests.hw.conftest`) belong to #device-fallback-identity; `tests/devices/test_session.py` with `test_alias_table`, and the `silo` fixture in `conftest.py`, belong to #device-aliases; #device-dedup adds the generation cases to `test_session.py`.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_session.py -q -p no:cacheprovider`, which #device-aliases writes and the parent only runs once its subtasks have landed. Input: `inventory` with the three adapters of `tests/hw/test_system.py::test_probe_visibility_and_ordinals` (GPU-1 sm_86 ordinal 1, GPU-2 sm_120a ordinal 0, GPU-3 hidden). Expected table: alias 0 the host CPU, alias 1 GPU-2, alias 2 GPU-1, GPU-3 absent, `session.default_alias == 1`. Failure case: `session.entry(3)` raises `DeviceLookupError` mentioning "alias 3" and the valid range "0 to 2".

#### [~] Local aliases {#device-aliases .contract}
Depends: #device-adapter-rename #device-fallback-identity #device-neon-target
Refs: 149

**Do.** Build the frozen `DeviceSession`: alias 0 is the one host CPU device, aliases 1 onward are the visible GPU adapters after runtime masks, discrete before integrated, and every entry records alias, UUID or fallback identity, backend, runtime ordinal and worker identity. Every visible GPU adapter gets an alias, even one without a krn backend.
**Needs.**
- `System.visible_adapters` (masks: CUDA already applied by the probe through `visible` and `ordinal` in `hw/devices/nvidia.py`; the AMD and Intel masks in `System.visible_adapters`), `System.default_gpu`, `System.cpu`, `System.memory` in `src/krn/hw/system.py`; `ReadingAdapter` in `hw/devices/base.py`.
- The identity, `Worker` and `DeviceRef` of #device-fallback-identity and the `neon` row of #device-neon-target.
- `System.target` (system.py L201-213) holds the x86 mapping inline and raises `HardwareError("No supported compiler target for arm64 ...")` on other CPUs, tested at `tests/hw/test_system.py::test_targets_and_plans` L152-155.
- `_device` in `hw/devices/nvidia.py` already reads `props.integrated`; `AppleProbe` has `hasUnifiedMemory()`; DRM and Intel adapters carry `pci_bus_id`.
- The test pattern of `tests/hw/test_system.py::test_probe_visibility_and_ordinals` and `tests/hw/test_devices.py::test_nvidia_masks`.
**Deliver.**
- `src/krn/hw/system.py`: `System.cpu_target`, the one helper for the host CPU row: `spr` with `amx_tile`, `avx512` with `avx512f`, else `avx2` on x86_64 or AMD64; `neon` on arm64 or aarch64; `HardwareError` ("No supported compiler target for riscv64 ... set KRN_TARGET for cross-compilation") otherwise. `System.target` uses it, so an arm64 host without a GPU now gets `neon`; update L152-155 of `test_targets_and_plans` to expect `neon` on arm64 and the "cross-compilation" error on riscv64. `System.cpu_adapter`: a cached `ReadingAdapter(kind=DeviceKind.CPU, source="host", backend="cpu", architecture=<cpu_target arch, None when unsupported>)` built from `System.cpu` and `System.memory`. `System.device(index_or_uuid)` becomes `System.adapter(uuid: str)`.
- `Adapter.integrated: bool | None`, carried by `_merged`: NVIDIA passes `props.integrated`, Apple `hasUnifiedMemory()`; otherwise `__post_init__` derives it from the PCI address (bus `00` is integrated, any other bus is discrete) and leaves it `None` without a PCI address.
- `src/krn/devices/session.py`:
```python
@dataclass(frozen=True, kw_only=True)
class DeviceEntry:
    alias: int
    ref: DeviceRef            # identity plus generation
    adapter: Adapter
    backend: str | None       # "cpu" for alias 0, else the vendor key "nvidia", "amd", "apple" or "intel"; None for an unknown vendor
    ordinal: int | None       # the runtime's own ordinal; CUDA ordinal 0 is its default device
    worker: Worker

@dataclass(frozen=True, kw_only=True)
class DeviceSession:
    generation: int
    worker: Worker
    entries: tuple[DeviceEntry, ...]
    default_alias: int        # System.default_gpu, else 0
    @classmethod
    def discover(cls, system: System, *, generation: int, worker: Worker) -> DeviceSession: ...
    def entry(self, selector: int | str | DeviceIdentity) -> DeviceEntry: ...
```
```python
cpu = krn.device(0)
gpu = krn.device(1)
# Persist gpu.identity.token, not the session alias 1.
```
  `backend` is the key into `runtime.api.MODULES`, which has no `"intel"` entry until the M3 feature #intel-gpu adds the backend, so `krn.device(k)` of such an alias raises `BackendUnavailable` naming that backend (#device-cache).
- Ordering rule (Proposed), applied to adapters of kind `GPU` (`SOFTWARE`, `NPU` and probe-reported `CPU` adapters get no alias): sort by (1) integrated last, an unknown `integrated` counts as discrete; (2) vendor groups in discovery order of `System.adapters`; (3) runtime ordinal, `None` last, which keeps the `CUDA_VISIBLE_DEVICES` order; (4) PCI bus id in string order; (5) `Adapter.index`. Discrete before integrated is the first key, so the result does not depend on which probe answered first.
- `src/krn/devices/exceptions.py`: `DeviceError(HardwareError)` and `DeviceLookupError(DeviceError, LookupError)` listing the valid aliases and identity tokens in its fix text.
- `tests/devices/test_session.py` with `test_alias_table` (the table of #device-registry's Check) and `test_silo_aliases`; `tests/devices/__init__.py` and the `inventory` re-export in `conftest.py` already exist from #device-fallback-identity, so the `silo` fixture resolves `inventory` there.
- `tests/devices/conftest.py` fixture `silo(inventory) -> System`, the facts of the owner's machine: `OS(system="Linux", release="6.17", distribution="Fedora Linux", distribution_version="44", architecture="x86_64")`; CPU `Intel(R) Core(TM) i9-14900` (`vendor=Vendor.INTEL`, 24 cores, 32 threads, `features={"avx", "avx2", "fma"}`, no `avx512f`); adapters in Linux probe order: an `NvidiaAdapter` RTX 5080 (uuid `GPU-5080`, `pci_bus_id="0000:01:00.0"`, `architecture="sm_120a"`, `ordinal=0`, `integrated=False`, `description="renderD129"`) and a `ReadingAdapter` `Intel(R) UHD Graphics 770` (`pci_bus_id="0000:00:02.0"`, `product_id=0xA780`, `driver="i915"`, `description="renderD128"`, no architecture). The render nodes are labels only; ordering never reads them.
- Update `tests/hw/test_system.py` L50 and L73-75 to `System.adapter("GPU-1")` and the alias error.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_session.py krn/krn.py/tests/hw/test_system.py -q -p no:cacheprovider`.
- `test_silo_aliases` on the `silo` fixture: alias 0 has `adapter.architecture == "avx2"` and token `intel/cpu/host/<host>`; alias 1 is the RTX 5080 (`nvidia/gpu/uuid/GPU-5080`, backend `nvidia`, ordinal 0); alias 2 is the UHD 770 (`intel/gpu/pci/0000:00:02.0`, backend `intel`, ordinal `None`); `session.default_alias == 1`. The same table results when the two adapters are passed in the opposite order.
- The three-adapter table of `test_alias_table` plus an adapter with no architecture and a `SOFTWARE` llvmpipe adapter: aliases 0 CPU, 1 GPU-2, 2 GPU-1, 3 the extra adapter; llvmpipe absent.
- Two discrete adapters at PCI 02 and 01 without ordinals sort 01 first.
- Failure case: `System.adapter("missing")` raises `HardwareError` containing "Select a unique".

#### [~] Duplicate adapters {#device-dedup .contract}
Depends: #device-aliases
Refs: 149

**Do.** Merge adapters from different providers only when physical evidence matches, never merge on a guess between identical cards, and make a topology change a new generation instead of a renumbering.
**Needs.**
- `same_adapter` (base.py L227, formerly `same_device`), `_merged` and the `System.detect` loop (system.py L124-155), which today merges on name head or product id and compares each adapter with earlier adapters of its own probe too.
- `tests/hw/test_system.py::test_same_device` and `::test_merged_detection`; the latter currently expects a descriptor-only WGPU record to merge into the first of two identical Intel GPUs, which is exactly the guess this task removes.
- The evidence kinds of #device-fallback-identity.
**Deliver.**
- Proposed rule in `hw/devices/base.py`: `same_adapter` is true only for equal UUID, equal canonical PCI bus id or equal registry id on both sides, and false for any unequal one of those; vendor and kind must agree. A separate `descriptor_match(first, second)` (vendor, kind, product id else name head) is a candidate test only.
- `System.detect` compares a provider's adapters only with adapters of earlier providers. A candidate merges when physical evidence matches, or when its descriptor matches exactly one earlier adapter and no other adapter of its own provider matches the same one. Otherwise the adapter is not merged and not aliased: it goes to a new field `System.unattributed` and a line in `probe_failures` such as "wgpu: 'Intel(R) Graphics' matches 2 adapters; not merged".
- `src/krn/devices/session.py`: `DeviceRegistry` (constructor takes a `Callable[[], System]` so tests inject a fixture system) with `session()` (lazy, generation 1, under a lock) and `rediscover()` (clears `System.detect`, builds generation n+1 and replaces the session), plus `registry()` and `rediscover()` at module level. The session never changes after construction. Aliases are numbered afresh in a new generation, and no handle of an older generation stays valid (#device-cache).
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/hw/test_system.py krn/krn.py/tests/devices/test_session.py -q -p no:cacheprovider`. Expected: two Intel adapters (PCI 00:02.0 and 03:00.0, same product id) plus a WGPU adapter without PCI give two adapters, `unattributed == (wgpu,)` and a `probe_failures` entry containing "matches 2 adapters". An NVIDIA adapter with UUID and PCI plus a WGPU adapter matching it alone gives one adapter that gained the architecture and keeps its UUID identity. Two identical WGPU adapters of one provider stay two. Two NVIDIA adapters with equal names and different UUIDs stay two. `DeviceRegistry.rediscover()` returns generation 2 and a ref taken before differs from the new ref of the same identity.

#### [~] Selection policy {#device-selection .contract}
Depends: #device-aliases
Refs: 149

**Do.** Choose the executing device by explicit launch selection, explicit device scope, unique resident input and startup default, in that order. CPU alias 0 does not imply CPU-first selection, and a mismatch raises without an implicit transfer.
**Needs.**
- `DeviceSession`, `DeviceRef` from the tasks above; `System.default_gpu` semantics (lowest runtime ordinal GPU with a target) already captured as `session.default_alias`.
- The cases of #launch-placement in `roadmap/02-runtime/launch-1.md`, which wires this policy into launches later.
- The current startup rule in `runtime/api.py` `default_device` (L334): `run.target` if set, else `System.target`.
**Deliver.** `src/krn/devices/placement.py`, pure and device-free:
```python
class Source(StrEnum):
    LAUNCH = auto(); SCOPE = auto(); RESIDENT = auto(); DEFAULT = auto()

@dataclass(frozen=True, kw_only=True)
class Selection:
    ref: DeviceRef
    source: Source

def same_ref(executing: DeviceRef, owner: DeviceRef) -> bool:
    return executing == owner   # the default admission: only memory of the executing device

def select(*, launch: DeviceRef | None, scope: DeviceRef | None, residents: Iterable[DeviceRef],
           default: DeviceRef, admits: Callable[[DeviceRef, DeviceRef], bool] = same_ref) -> Selection: ...
def startup_default(session: DeviceSession, run_target: str | None) -> DeviceEntry: ...
```
- `select` takes the first of `launch`, `scope`; otherwise the single distinct resident; otherwise `default`. Two distinct residents without an explicit choice raise `PlacementError` ("cannot infer the device"). With a chosen device, any resident the `admits` predicate refuses raises `PlacementError` naming both refs and the fix "copy explicitly with device.to_device; krn never copies for you". Proposed: `admits` defaults to same device; #device-argument-access supplies the peer-access contract.
- `startup_default`: a CPU `run_target` selects alias 0; a GPU `run_target` selects the first entry whose `adapter.target.arch` equals it, else `DeviceLookupError` listing the visible architectures; no `run_target` selects `session.default_alias`, which is a GPU whenever one is usable.
- `PlacementError(DeviceError)` in `devices/exceptions.py`.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_placement.py -q -p no:cacheprovider`. Cases from #launch-placement with refs GPU1, GPU2, CPU: residents GPU2 and no scope select GPU2 with `Source.RESIDENT`; scope GPU1 with resident GPU2 raises; launch GPU2 inside scope GPU1 with resident GPU2 selects GPU2; residents GPU1 and GPU2 without explicit choice raise "cannot infer"; no residents selects the default. On the `silo` fixture session, `startup_default(session, None).alias == 1` and `startup_default(session, "avx2").alias == 0`. Failure case: `startup_default(session, "sm_90a")` on a session without it raises `DeviceLookupError` containing "sm_90a".

### [~] Context identity {#device-cache .contract}
Depends: #device-aliases #device-dedup #device-selection #device-fallback-identity
Refs: 7, 8

**Do.** Replace architecture-keyed runtime contexts and stream caches with the accepted physical `DeviceRef` and generation, preserving distinct same-architecture adapters. This task owns the `runtime/api.py` contract and the CPU backend; the Metal and CUDA backends follow in their own tasks.
**Needs.**
- `runtime/api.py`: `Device` (L245), `Device.current` (L261), `Backend` (L312, `device(target)`), `MODULES` (L321), `BackendUnavailable` (L329), `default_device` (L334), `device_of` (L341, `@cache` on `Target`, the architecture key).
- `runtime/runtime.py`: `CPUDevice` (L936), `CPUBackend` (L1051, key `(target.arch, workers)`).
- Callers of `Backend.device`: `tests/conftest.py` (`gpu` fixture, L85-91), `tests/helpers/mirror.py` (L113, `MirrorBackend`), `tests/helpers/gdb_launch.py` (L19), `tests/runtime/test_runtime.py` L77, `tests/runtime/test_metal_backend.py` L202.
**Deliver.**
- `runtime/api.py`: `Device.entry: DeviceEntry` with read-only `ref`, `identity`, `alias`, `adapter` and `kind`; `Device.__repr__` showing alias, identity token and architecture; `Device.require_current()` raising `StaleDeviceError(DeviceError)` ("generation 1 was replaced by generation 2; look the device up again") when `ref.generation` is not the registry's current one, called by `launcher`, `stream`, `launch_stream`, `empty` and `to_device`. `Backend.device(target)` becomes `Backend.open(entry: DeviceEntry) -> Device`. `device_of(target)` becomes `open_device(entry)` with the same `MODULES` lookup; a missing module raises `BackendUnavailable` naming the adapter, its identity token and the backend key ("Intel(R) UHD Graphics 770 (intel/gpu/pci/0000:00:02.0) needs the llvmlite SPIR-V backend, which krn does not have yet. Instead: use another alias, krn.device(1), or krn.configure(backend='emulator')". The planned backend is Mojo for an Apple GPU, llvmlite SPIR-V for an Intel GPU and hip-python for an AMD GPU. New `device(selector: int | str | DeviceIdentity) -> Device` is `open_device(registry().session().entry(selector))`, a lookup that never changes a scope. `default_device()` stays `@retained` and returns `open_device(startup_default(registry().session(), current_settings().run.target))`.
- `runtime/runtime.py`: `CPUDevice(target, settings=None, *, entry=None)` where `entry` defaults to alias 0 of the current session; `CPUBackend.open` caches by `(entry.ref, target.arch, workers)`. Proposed: the CPU keeps arch and worker count in its key because they are settings of its pool, not identity. Its target is `run.target` when that is a CPU target, else `entry.adapter.target` (`avx2` on silo, `neon` on the Mac), else the `HardwareError` of `System.cpu_target`; no nominal row is substituted.
- Test updates for the renamed `Backend.open`; a recording stand-in backend installed through `api.MODULES`, as `tests/helpers/mirror.py` already does.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/runtime/test_runtime.py krn/krn.py/tests/devices -q -p no:cacheprovider`. With `run.target=avx512` (set by `tests/conftest.py`), `krn.device(0) is host.Device.current()` and `krn.device(0) is krn.device(0)`; with `run.target` unset on the Mac, `krn.device(0).target.arch == "neon"`. Two `DeviceEntry` values of a session with two adapters of the same architecture open to two different stand-in devices, each opened once. On the `silo` fixture, `open_device` of alias 2 raises `BackendUnavailable` containing "Intel(R) UHD Graphics 770" and "llvmlite SPIR-V backend". Failure case: after `registry().rediscover()`, `old_device.launcher(saxpy, Items(8))` raises `StaleDeviceError` matching "generation 1". Guard for this task: `rg -n 'device_of' krn/krn.py/src krn/krn.py/tests` prints nothing and `rg -n 'self\._devices' krn/krn.py/src/krn/runtime/runtime.py` shows only `(entry.ref, ...)` keys; the Metal and CUDA dictionaries keyed by `target.arch` are removed, and checked, by #device-cache-metal and #device-cache-cuda.

### [~] Metal device by registry id {#device-cache-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #device-cache
Refs: 7, 8

**Do.** Open each Metal adapter through its own `MTLDevice` and cache the `MetalDevice` by `DeviceRef`, so the backend no longer assumes the system default device.
**Needs.**
- `MetalDevice.__init__` (metal.py L431) calls `Metal.MTLCreateSystemDefaultDevice()`; `MetalBackend` (L545) caches by `target.arch`; `AppleProbe.discover` (hw/devices/apple.py) already enumerates `Metal.MTLCopyAllDevices()` and stores the registry id (#device-fallback-identity moves it to `Adapter.registry_id`).
- The `boundary` fixture and its `Core` fake in `tests/runtime/test_metal_backend.py` (L79-150): `Core` has no `registryID()` and the fake `Metal` has no `MTLCopyAllDevices`, so neither the lookup nor the two-device check can run until the fake grows them.
**Deliver.**
- `MetalDevice(target, settings=None, *, entry=None)`. With an `entry`, `self.core` is the member of `MTLCopyAllDevices()` whose `registryID()` equals `entry.adapter.registry_id`, else `MetalError("registry id N is not among the system's Metal devices")`. With `entry=None` (hardware callers such as the `metal_gpu` fixture in `tests/conftest.py`), the entry is the one of the current session whose registry id is that of `MTLCreateSystemDefaultDevice()`. `MetalBackend.open(entry)` with `_devices: dict[DeviceRef, MetalDevice]`.
- The fake: `Core.registry` (default 1) with `registryID()`, `fake.MTLCopyAllDevices = lambda: devices` over a list of `Core`s, a second `Core(registry=2)` fixture, and a helper `entry_for(core)` that builds a `DeviceEntry` through `DeviceSession.discover` from a one-adapter `System` (`ReadingAdapter(vendor=Vendor.APPLE, architecture="apple_m4", registry_id=core.registry)`). The `device` fixture and the cases at L202-210 and L362-365 pass `entry=` to `MetalDevice`.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/runtime/test_metal_backend.py krn/krn.py/tests/runtime/test_metal.py -q -p no:cacheprovider` on the Mac. With the extended fake exposing two devices of the same family and registry ids 1 and 2, `backend.open(e1) is not backend.open(e2)`, their `core.registryID()` are 1 and 2, and `backend.open(e1) is backend.open(e1)`. Failure case: an entry whose registry id the fake does not list raises `MetalError` matching "registry id". Guard: `rg -n '_devices\[target\.arch\]' krn/krn.py/src/krn/runtime/metal.py` prints nothing.

Triage, 2026-11-12: partly built. Missing: MetalError on an unknown registry id (the failure case); per-DeviceRef caching; the two-device proof is hardware-blocked.

### [-] CUDA device by ordinal {#device-cache-cuda}
Depends: #device-cache #tooling-hosts
Refs: 7, 8

**Do.** Open each NVIDIA adapter at its runtime ordinal and cache the `CUDADevice` by `DeviceRef`, replacing the one-device-per-architecture dictionary.
**Needs.** `CUDADevice.__init__(target, settings, ordinal=0)` (cuda_backend.py L562) already takes an ordinal; `CUDABackend.device` (L800) never passes one and caches `_devices[target.arch]`; `Adapter.ordinal` is the CUDA ordinal after `CUDA_VISIBLE_DEVICES` (hw/devices/nvidia.py). The module imports `cuda.core` at its top, which the Mac lacks (`import krn.runtime.cuda_backend` fails there with `ModuleNotFoundError: cuda`), so anything that imports it runs only where the wheels are installed, which is silo.
**Deliver.** `CUDADevice(target, settings=None, ordinal=0, *, entry=None)` with `entry` defaulting to the first NVIDIA entry of that architecture; `CUDABackend.open(entry)` building `CUDADevice(entry.adapter.target, ordinal=entry.ordinal, entry=entry)` and caching in `_devices: dict[DeviceRef, CUDADevice]`. `ThreadContext` (cuda_context.py) is not changed: its once-per-thread flag cannot serve two devices driven from one thread, which #launch-driver-rebind owns, and this task adds no test that does. Tests: `tests/devices/test_session.py::test_cuda_entries_carry_ordinals` (imports no CUDA module) and `tests/runtime/test_cuda_backend.py::test_cuda_backend_opens_by_ref`, marked `hardware`.
**Check.** Two steps, only the second needs silo.
- On the Mac, device-free: `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_session.py -q -p no:cacheprovider` and `mb run --env krn krn-ruff`. Two sm_86 adapters in a fixture session give entries with `backend == "nvidia"` and `ordinal` 0 and 1 and different refs.
- On silo, as a job (silo must first be synced as a job host, #tooling-hosts): `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k cuda`; the `krn-hardware` task sets `KRN_HARDWARE=1`. `test_cuda_backend_opens_by_ref` replaces `CUDADevice` with a recording class and checks that two entries of architecture sm_120a with ordinals 0 and 1 give two distinct devices with those ordinals, that the same entry twice gives one, and that the real RTX 5080 entry opens with `device.ordinal == 0`. Failure case: `BACKEND.open` of a Metal entry raises `TypeError` matching "nvidia backend". Guard: `rg -n '_devices\[target\.arch\]' krn/krn.py/src/krn/runtime/cuda_backend.py` prints nothing.

Triage, 2026-11-12: built, its proof to redo. CUDADevice requires an adapter ordinal and raises TypeError without one (cuda_backend.py 457-460); devices are built per adapter in api._build_device and DeviceSession.discover (api.py 639-642). The cited CUDABackend class no longer exists and tests/runtime is absent, so the Check paths are stale;…. Next proof: tests/integration case on each owned card (tests/integration/test_usable.py already runs every listed device); CUDA_VISIBLE_DEVICES=1 on crimson shows ordinal 0.

Retired, 2026-11-13: its `CUDABackend.open(entry)` and `_devices: dict[DeviceRef, CUDADevice]` are retired by CONTRIBUTING rule 4 (one `Device` class, no `DeviceRef`).

### [~] Stream ownership {#device-stream-validation}
Depends: #device-cache #allocator-contract #device-cache-metal #device-cache-cuda
Refs: 7, 8

**Do.** Reject a stream from a different executing device or context before driver submission, even when peer memory is accessible, and verify two same-architecture identities with host fixtures.
**Needs.**
- `launch_stream` in `runtime.py` (L969, accepts any `CPUStream`), `cuda_backend.py` (L602, accepts any `CUDAStream` of any device) and `metal.py` (L466, already raises `TypeError("the current stream belongs to another device")` when `device is not self`).
- The explicit stream parameters `CUDADevice.to_device(array, stream)`, `CUDATensor.to_host(stream)`, `MetalTensor.to_host(stream)`; the `current_stream` context variable and `Stream.device` in `runtime/api.py`.
- The existing cross-device cases in `tests/runtime/test_metal_backend.py` L360-365.
- Waits on #allocator-contract (roadmap/02-runtime/allocation-contracts.md), which is open and outside this feature: it is a declared dependency here, so allocation ownership is settled before streams are validated.
**Deliver.** `src/krn/devices/access.py::require_stream_owner(stream_device: Device, executing: Device) -> None` raising `StreamOwnerError(DeviceError, TypeError)` unless `stream_device is executing` (a context is the opened `Device` object, and `open_device` returns one per ref and generation). The message keeps the words "another device", names both identity tokens and generations, and the fix is "create the stream with `device.stream()` of the executing device". The function takes exactly these two parameters, so no peer-access input can change its result. Call it from the three `launch_stream` methods and from the explicit `stream=` paths. This task creates `access.py`; #device-argument-access extends it.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_access.py krn/krn.py/tests/runtime/test_metal_backend.py krn/krn.py/tests/runtime/test_runtime.py -q -p no:cacheprovider`. Two stub devices carrying refs of equal architecture and different identities: `require_stream_owner` raises matching "another device". Same identity, a generation 1 stream on a generation 2 device raises matching "generation". `inspect.signature(require_stream_owner)` has exactly the two parameters. The existing Metal cases still pass. Failure case on the CPU backend: a stream of a second `CPUDevice` used as current stream of the first raises `StreamOwnerError`.

### [~] Argument access {#device-argument-access .contract}
Depends: #device-cache #allocator-contract #device-cache-metal #device-cache-cuda #device-stream-validation
Refs: 7, 8

**Do.** Validate argument memory against the executing device and the admitted peer-access contract, separately from stream ownership, and refuse unproven access before submission.
**Needs.**
- `SourceLauncher.plan` (runtime.py L524), which every `encode` of the three launchers calls first; `extent` is only called for the aliasing warning, so it is not the hook.
- The tensor classes `CPUTensor` (no device today), `MetalTensor.gpu` and `CUDATensor.gpu`; struct arguments are dataclasses (`tensor_extents` at runtime.py L714 shows the traversal).
- No peer-access contract exists yet. #device-transfer-routes and #memory-probe admit measured routes later.
- Waits on #allocator-contract (roadmap/02-runtime/allocation-contracts.md, open and outside this feature) as well as on #device-stream-validation: argument ownership follows the allocation owner it defines.
- `devices/access.py` and the backend files written by #device-stream-validation, which is why this task depends on it. #launch-owned-arrays later lifts `device_ref` to the frontend `Tensor` and to imported arrays.
**Deliver.** In `src/krn/devices/access.py`: `AccessContract` (frozen; `admitted: frozenset[tuple[DeviceRef, DeviceRef]]` of (executing, owner), empty by default) with `admits(executing, owner)`, and `require_argument_access(executing, owner, contract)` raising `AccessError(DeviceError)` with "argument memory of {owner} cannot be read by launches on {executing}: no verified peer-access contract" and the fix "copy it with device.to_device(x.to_host()) or run the launch on {owner}". A read-only `device_ref` property on the three tensor classes (CPU: alias 0 of the current session; others: `self.gpu.ref`). `SourceLauncher.plan` checks every tensor argument, struct fields included, before capture; a raw `np.ndarray` counts as host memory. #device-selection's `select` receives `contract.admits` as its `admits` predicate.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_access.py krn/krn.py/tests/runtime/test_runtime.py -q -p no:cacheprovider`. Executing GPU1 with an argument owned by GPU2 of the same architecture raises `AccessError` "no verified peer-access contract"; a contract admitting (GPU1, GPU2) passes; owner equal to executing passes; with that contract in place `require_stream_owner` still raises for the same pair of devices, so the two checks stay independent. On the CPU backend, a `CPUTensor` whose `device_ref` is monkeypatched to a foreign ref makes `device.launcher(saxpy)(...)` raise `AccessError` before any compile (the launcher's `_plans` stays empty).

Retired, 2026-11-13: its case (4) tests `machine_label` with a monkeypatched `socket.gethostname` and stub devices, which the no-fakes rule forbids; cases (1) to (3) need two cards and belong to #device-selection.

State, 2026-11-13: a tensor of another device is refused by name (`PlacementError`; `tests/integration/test_memory_access.py`, examples 013 and 828). Open: peer access between two cards.

### [~] Identity cases {#device-session-cases}
Depends: #device-stream-validation #device-argument-access
Refs: 7, 8, 9

**Do.** Verify that mask reordering, duplicate provider discovery, stale generations and same-architecture adapters keep their correct physical identities in cache keys and evidence.
**Needs.** The `cuda_devices` fixture and the physical/compute fakes of `tests/hw/test_devices.py::test_nvidia_masks`; `inventory` and `DeviceRegistry`; the recording stand-in backend of #device-cache; `tests/_internals/compat/plugin.py` `Recorder.pytest_runtest_makereport` (L52-68), which builds the evidence name inline as `machine=f"{host} {device.target.arch}"` and only for measured hardware items, and `krn/_internals/compat/measured.py` `Record`/`slug`.
**Deliver.**
- `tests/devices/test_session_cases.py` with four cases: (1) `CUDA_VISIBLE_DEVICES` reorder: two cards (RTX 5080 at PCI 01, RTX 3090 at PCI 02) exposed in swapped order change aliases and ordinals but not identity tokens; (2) the same card reported by two providers gives one alias; (3) after `rediscover()` old refs, cache keys and handles are stale and a new lookup returns generation 2; (4) two same-architecture adapters open to two devices with different cache keys.
- Evidence naming: extract the inline expression into a module-level `machine_label(device: Device, session: DeviceSession) -> str` in `tests/_internals/compat/plugin.py` and call it from `Recorder`. Proposed: it returns `"{host} {arch}"` with `host = socket.gethostname().split(".")[0]`, plus the first 8 characters of `device.identity.key` only when the session holds more than one adapter of that architecture, so existing single-card file names (`silo-sm-120a`) stay and two cards of one architecture no longer overwrite each other's rows in `measured.write`.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_session_cases.py -q -p no:cacheprovider`. Case (1): with exposed order (PCI 02, PCI 01), alias 1 is the RTX 3090 with ordinal 0 and its token still names its own UUID. Case (4), calling `machine_label` directly with `socket.gethostname` monkeypatched to "box": two stub sm_86 devices with UUIDs `GPU-aaaa1111` and `GPU-bbbb2222` in one session give `box sm_86 GPU-aaaa` and `box sm_86 GPU-bbbb`, while a session with one sm_86 adapter gives `box sm_86`. Failure case: using a generation 1 handle after `rediscover()` raises `StaleDeviceError`.

### [-] Fallback identity {#device-fallback-identity .contract}
Depends: #device-adapter-rename
Refs: 7, 8

**Do.** Declare the scope and confidence of a device identity when UUID or PCI information is absent, and refuse automatic cross-provider deduplication without matching evidence. This task starts the `krn.devices` package.
**Needs.** `Adapter` fields `uuid`, `pci_bus_id`, `product_id`, `source`, `index` and `canonical_pci` (hw/devices/base.py); `hw/enums.py` (`Vendor`, `DeviceKind`); `AppleProbe._device` and `_apple` (apple.py L101, L124), which today put the Metal registry id into `uuid`, although a registry id lasts only until reboot; `_merged` in `hw/system.py`.
**Deliver.**
- `hw/enums.py`: `Evidence` (`UUID`, `PCI`, `REGISTRY`, `HOST`, `DESCRIPTOR`), `Scope` (`HOST`, `BOOT`, `PROCESS`), `Confidence` (`EXACT`, `INFERRED`), all `StrEnum` with `auto()`.
- `hw/devices/identity.py`: frozen `DeviceIdentity(vendor, kind, evidence, key)` with derived `scope`, `confidence` and `token` (`"nvidia/gpu/uuid/GPU-1"`), plus `Adapter.identity`. Proposed derivation: UUID gives (UUID, HOST, EXACT); PCI bus id alone gives (PCI, HOST, EXACT); Metal registry id gives (REGISTRY, BOOT, EXACT); the host CPU (kind `CPU`, source `host`) gives (HOST, HOST, EXACT) keyed by the short hostname; otherwise (DESCRIPTOR, PROCESS, INFERRED) with key `"{source}:{index}:{name}"`. A DESCRIPTOR identity never equals or merges with another identity by itself.
- `Adapter.registry_id: int | None`, carried by `_merged`; `apple.py` fills it and stops writing the registry id into `uuid`.
- `tests/devices/__init__.py`, `tests/devices/conftest.py` (re-exports the `inventory` and `cuda_devices` fixtures from `tests.hw.conftest`, where they live today) and `tests/devices/test_identity.py`.
- `src/krn/devices/__init__.py` (docstring only; #device-public-surface writes the export list, so no other task edits it) and `src/krn/devices/identity.py`: `Worker(host, process)` (`Worker.current()` uses `socket.gethostname().split(".")[0]` and `os.getpid()`; only `host` is stable) and `DeviceRef(identity, generation)`, which rejects `generation < 1`. Other modules import from the submodules.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/hw/test_devices.py krn/krn.py/tests/devices/test_identity.py -q -p no:cacheprovider`. Inputs and expected tokens: NVIDIA with `uuid="GPU-1"` gives `nvidia/gpu/uuid/GPU-1`, HOST, EXACT; Intel with only `pci_bus_id="0000:00:02.0"` gives `intel/gpu/pci/0000:00:02.0`; Apple with `registry_id=4294968321` gives `apple/gpu/registry/4294968321`, BOOT; a WGPU adapter with only a name gives a DESCRIPTOR, PROCESS, INFERRED identity; the host CPU with `socket.gethostname` monkeypatched to "silo.lan" gives `intel/cpu/host/silo`. Failure case: a DESCRIPTOR identity compared with a UUID identity of the same name is not mergeable, and `DeviceRef(identity, 0)` raises `ValueError` ("generation starts at 1").

Retired, 2026-11-13: its `DeviceIdentity`, `DeviceRef`, `Worker` and `Adapter.identity` are retired by CONTRIBUTING rule 4 (one `Device` class); the built `Evidence` tokens stay under #device-registry.

### [~] Device facts {#device-facts .contract}
Refs: 7, 8

**Do.** Separate frozen compilation capabilities from live runtime telemetry and invalidate specialization when the relevant capability or toolchain fingerprint changes. Accepted when its subtasks and the facts test pass.
**Needs.** `Adapter.limits`, `memory`, `features`, `target`, `telemetry()`, `snapshot()` and `Telemetry.sources` (hw/devices/base.py); the program digests in `CUDADevice.program` (cuda_backend.py L682), `MetalDevice.program` (metal.py L538), `CPUDevice.program` (runtime.py L1030).
**Deliver.** Nothing of its own: `src/krn/devices/facts.py` and `tests/devices/test_facts.py` are created by #device-static-facts and extended by #device-live-facts and #device-capability-errors; `test_compile_facts_ignore_readings` is written by #device-live-facts, the first task that has both a fingerprint and a reading.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_facts.py -q -p no:cacheprovider`. Two readings of one device that differ in free memory and clock leave `device.fingerprint` unchanged; changing the fake toolchain string changes it. Failure case: `CompileFacts` has no field named after a telemetry value (the test lists the field names and fails if one matches a `Telemetry` field).

#### [~] Compile facts {#device-static-facts .contract}
Depends: #device-aliases #device-cache #device-cache-metal #device-cache-cuda #device-argument-access
Refs: 7, 8

**Do.** Expose typed architecture, subgroup, dtype and resource limits as specialization inputs while excluding changing free-memory and clock samples.
**Needs.** `Adapter.target` (`Target.warp_size`, `shared_bytes`, `storage`, `mma`, `features` in facts/targets.py), `DeviceLimits` (`subgroup_size(s)`, `max_threads_per_block`, `shared_memory_per_block`, `registers_per_block`, `compute_units`), `DeviceMemory.max_buffer_length` and `unified`; `Telemetry` is the live side and must not appear here. Edits `runtime/api.py` after #device-argument-access, on which it depends for that reason.
**Deliver.** `CompileFacts` in `src/krn/devices/facts.py` (created here, with `tests/devices/test_facts.py`): frozen, with the descriptive `name` and `source` (the adapter's name and probe, for error messages, and kept out of the fingerprint), `arch`, `target`, `subgroup_sizes: tuple[int, ...] | None` (None when neither the probe nor the target says), `storage`, `mma`, `max_threads_per_block`, `shared_memory_per_block`, `registers_per_block`, `compute_units`, `max_buffer_length`, `unified_memory`, and a `fingerprint` (cached SHA-256 of the sorted fields). Not included: `max_clock_mhz`, `memory.total` and everything in `Telemetry`. `DeviceEntry.facts` (cached) and `Device.facts`, which raises `ProbeError` when the adapter has no compile target.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_facts.py -q -p no:cacheprovider`. Two adapters identical except `memory_free_bytes` in telemetry give equal fingerprints; the same two with `shared_memory_per_block` 49152 versus 101376 give different ones; an RTX 5080 fixture reports `subgroup_sizes == (32,)` and `Dtype.F16` in `storage`; the `silo` host CPU reports `arch == "avx2"`. Failure case: `entry.facts` of an adapter with `architecture=None` raises `ProbeError` naming the adapter.

#### [~] Toolchain key {#device-toolchain-key}
Depends: #device-static-facts
Refs: 7, 8

**Do.** Put the capability fingerprint and a toolchain string into each backend's program digest and into `Device.fingerprint`, so a changed capability or compiler invalidates cached specializations.
**Needs.** the cuda.bindings driver version and the libNVVM version that cuda.core reports, the llvmlite version for the llvmlite CPU backend (nothing reads it yet), and the `program` methods named above (the Apple GPU one waits for its backend). A changed fingerprint arrives in a running process only through `rediscover()`, which builds a new generation and so new devices; on disk it arrives through the digest. Edits `runtime/api.py` (`Device.toolchain`, `Device.fingerprint`) and the same backend files as the tasks before it in the chain. `runtime/runtime.py` imports names from `.cpu` directly (L52), so a patched `cpu.llvmlite_version` would not reach a from-imported copy.
**Deliver.** `llvmlite_version() -> str` in `runtime/cpu.py`, `@cache`, the installed llvmlite version string. `Device.toolchain` per backend (Proposed: `cuda_toolchain()`, `@cache`, "cuda-bindings M.m libnvvm N.m" from the versions cuda.core reports; `llvmlite_version()`; the Apple GPU backend adds the Mojo toolchain version when it exists) and `Device.fingerprint = sha256(facts.fingerprint + toolchain)`; the three digests include it. `CPUDevice.toolchain` calls `cpu.llvmlite_version()` through the module (`from . import cpu` in `runtime.py`, not a from-import of the function), so the lookup happens at call time.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_facts.py krn/krn.py/tests/runtime/test_runtime.py -q -p no:cacheprovider`. With `monkeypatch.setattr(cpu, "llvmlite_version", lambda: "llvmlite 0.99")` in place of the real value (and `Device.toolchain` read fresh), `CPUDevice.program` of the same source returns a program with a different digest than before the patch, and both build once each. Failure case: two devices with equal facts and equal toolchain have equal `fingerprint` (the test fails if it depends on the alias).

#### [~] Runtime facts {#device-live-facts .contract}
Depends: #device-aliases #device-cache #device-toolchain-key
Refs: 7, 8

**Do.** Return timestamped optional memory and telemetry readings with provenance, without treating them as constant compiler facts.
**Needs.** `Adapter.snapshot()` and `sample(interval=)` (base.py), `Telemetry` with its `sources` mapping and `attributed(source)`; the host CPU adapter of #device-aliases has no reader yet; `psutil` is an optional import in `hw/host.py`. Edits `runtime/api.py` and `hw/system.py` after the earlier tasks of the chain.
**Deliver.** `tests/devices/test_facts.py::test_compile_facts_ignore_readings` (the parent's check: two readings of one device that differ in free memory and clock leave `device.fingerprint` unchanged, and `CompileFacts` has no field named like a `Telemetry` field). `Reading` in `devices/facts.py`: frozen, `identity`, `taken_at` (aware UTC `datetime`), `interval: float | None`, `telemetry: Telemetry`, with `memory_free`, `memory_total` and `memory_used` read from it. `Device.readings(*, interval: float | None = None) -> Reading`, never cached; unknown values stay `None` with no `sources` entry. A host CPU telemetry reader on `System.cpu_adapter` using `psutil` (available memory, utilization), attributed to "psutil".
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_facts.py -q -p no:cacheprovider`. A fake adapter whose reader counts calls: two `readings()` calls read twice and return distinct `taken_at`; fields the reader leaves unset are `None` and absent from `telemetry.sources`; `readings(interval=0.1)` goes through `sample`. Failure case: `readings(interval=0)` raises `ValueError` "interval must be positive and finite" (the existing `Adapter.sample` message).

#### [x] Capability failures {#device-capability-errors .contract}
Depends: #device-static-facts #device-live-facts
Refs: 7, 8

**Do.** Distinguish unavailable probing from unsupported execution, and name the feature, target and supported alternative in each explicit-request error.
**Needs.** `TargetError(feature, target, reason, instead)` (compiler/errors.py L56) for confirmed absence; `ProbeError(message, fix)` (hw/exceptions.py) for a fact the probe could not provide; `Feature` and `Dtype` in facts/targets.py (`Feature` is a `StrEnum` with underscore values such as `async_copy`); AGENTS.md: never ignore, downgrade or skip silently. Writes `devices/facts.py` and `tests/devices/test_facts.py` after #device-live-facts, on which it depends for that reason.
**Deliver.** `CompileFacts.require(capability: Feature | Dtype, *, instead: str)` and `CompileFacts.require_limit(name: str, needed: int, *, instead: str)`. A capability absent from a known target table, or a limit below `needed`, raises `TargetError` ("async_copy is not available on apple_m4: the apple_m4 table does not list it. Instead: ..."). A limit that is `None` raises `ProbeError` ("cannot tell whether shared_memory_per_block >= 65536 on Intel Graphics: the wgpu probe reported none. Instead: ..."); the adapter name and probe come from `CompileFacts.name` and `CompileFacts.source`. `HardwareError` and `ProbeError` re-exported from `src/krn/errors.py`.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/devices/test_facts.py -q -p no:cacheprovider`. `Feature.ASYNC_COPY` on the `apple_m4` fixture (every `apple_m*` row lists `TENSOR_CORE` but not `ASYNC_COPY`) raises `TargetError` whose text contains "async_copy", "apple_m4" and "Instead:". `require_limit("shared_memory_per_block", 65536, ...)` on an adapter with that limit `None` raises `ProbeError`, not `TargetError`, and the text contains the limit name, the adapter name and the alternative.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 645_dense_pipeline_gemm_with_async_copies.py:104-106 (stages=2 on a target without ASYNC_COPY refused; TargetError text asserted to contain "ASYNC_COPY"; run on apple_m4); 315_diagnostics_render_errors_with_rich.py:83 and :92 (captured TargetError for cluster.sync on sm_89 and apple_m4 asserted to contain the feature, the target and "Instead:"); 300_diagnostics_render_a_useful_failure.py:124-127 (error.feature == "cluster.sync", error.target == "sm_89", and "CLUSTERS" in the apple_m4 text). Not shown by an example: Accepting the TargetError half (feature, target, alternative). Not exampled: the ProbeError half (a limit the probe could not report). No example can make the card report None. CompileFacts.require and require_limit are not in src (grep), so the examples exercise capture-time TargetError, not the named methods.

### [~] Public device surface {#device-public-surface}
Depends: #device-cache #device-selection #device-stream-validation #device-argument-access #device-static-facts #device-live-facts #device-capability-errors #tooling-hosts #module-runtime #api-exports
Refs: 7, 8

**Do.** Export the device registry and handle lookup from the public modules, show on silo and on the Mac that every alias with a backend runs a kernel, and say what works in the docs.
**Needs.** `src/krn/__init__.py` (imports `host` at L108 and lists names in `__all__`), `runtime/host.py` (re-exports `Device`, `default_device`), `tests/test_public_surface.py` (`PUBLIC_MODULES`, L19), `README.md`, `CHANGELOG.md`, the pages `../krn.dev/src/content/docs/language/devices.md` and `launching.md` (separate repository). The names to export are created by the tasks it depends on: `AccessContract` and `AccessError` (access), `StreamOwnerError` (stream), `CompileFacts` (static facts), `Reading` (live facts), `StaleDeviceError` (cache), `PlacementError` (selection).
**Deliver.**
- The export list of `src/krn/devices/__init__.py` (`DeviceIdentity`, `DeviceRef`, `Worker`, `DeviceEntry`, `DeviceSession`, `DeviceRegistry`, `registry`, `rediscover`, `Source`, `Selection`, `select`, `startup_default`, `AccessContract`, `CompileFacts`, `Reading`, the `DeviceError` family).
- In `krn/__init__.py`: `from krn import devices` and `from krn.runtime.api import device`, with `"device"` and `"devices"` in `__all__` and the module docstring table updated; `host.device` and `host.DeviceKind`; `"krn.devices"` added to `PUBLIC_MODULES`; one CHANGELOG bullet and a README sentence.
- In the krn.dev pages: replace the "Planned device registry" caution with the runnable `krn.device(0)` and `krn.device(1)` snippet and keep the planned labels for device scopes, `add_two[d](x)` and `with d:`, which #launch-device-context and #launch-selectors own.
- `tests/devices/test_usable.py`, marked `hardware`: for every entry of the live session, an entry with a backend runs a saxpy through `krn.device(entry.alias)` and matches numpy, and an entry without one raises `BackendUnavailable` naming its backend key.
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/test_public_surface.py -q -p no:cacheprovider` passes with `krn.devices` listed. `mb run --env krn python -c "import krn; print(krn.device(0).kind.value, krn.devices.registry().session().generation)"` prints `cpu 1`. On the Mac: `mb run --env krn env KRN_HARDWARE=1 python -m pytest krn/krn.py/tests/devices/test_usable.py -q -p no:cacheprovider` runs alias 0 (`neon`) and checks that alias 1 (Metal) raises `BackendUnavailable` naming the Apple GPU backend (Mojo) and `krn.configure(backend='emulator')`. On silo, as a job (synced as a job host by #tooling-hosts): `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k usable` (the task sets `KRN_HARDWARE=1`) runs alias 0 (the i9-14900 on the CPU backend, `avx2`, no AVX-512) and alias 1 (the RTX 5080), and checks that alias 2 is the UHD 770 and `krn.device(2)` raises `BackendUnavailable` containing "llvmlite SPIR-V backend". Failure case: `krn.device(99)` raises `DeviceLookupError` with the valid aliases in the message.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): keep `krn.devices` as the function, rename the internal package to a private name and export the error classes from `krn`.

State, 2026-11-13: `device`, `devices` and the registry lookup are in the public manifest and every Mac device runs a kernel (examples 003, 005, 013; `test_registry_lookup.py`). Open: the silo run.

### [-] Portable device examples {#device-example-port}
Depends: #device-public-surface #device-cache-metal #api-client-check #lang-debug-module #lang-vocabulary-example
Refs: 7, 8, 9

**Do.** Make the 25 examples that assert a CPU device run on native Metal and on CPU by dropping the device-class assertion and the private `CPUDevice` import and replacing host writes through `.array` with `to_device` and `to_host`, as `examples/working/contracts/arrays/12_square_root.py` already does.
**Needs.**
- The 25 files: `m1_contracts/arrays/01_saxpy`, `05_tile_methods`; `m1_contracts/language/07_python_in_kernels`, `08_helper_functions`; `m1_contracts/math/02_gelu`, `06_bit_tricks`; `m1_contracts/numerics/09_emulator_vs_backend`, `11_cpu_backend`; `m2_primitives/atomics/02_histogram_atomics`; `m2_primitives/collectives/03_block_reduction`, `06_warp_shuffles`, `07_cooperative_groups`; `m2_primitives/diagnostics/04_print_assert_bounds`, `05_deadlock`; `m2_primitives/reductions/01_softmax_rows`; `m3_profiling/debugging/01_breakpoints`, `02_agent_breakpoints`, `05_attach_to_process`; `m4_dense_algebra/matmul/01_gemm_tiles`; `m5_async_execution/asyncio/01_async_streams`; `m5_async_execution/launches/02_graphs`, `03_fast_launch`; `m9_text/tokenization/01_cutok_tiles`; `m10_sparse_algebra/formats/01_sparse`; `m15_attention/attention/01_flash_attention`.
- Measured state: 11 pass natively once the assertion goes (flash_attention, saxpy, tile_methods, helper_functions, gelu, bit_tricks, histogram_atomics, softmax_rows, gemm_tiles, async_streams, fast_launch). Ten call `krn.emulate` with CPU tensors and fail on device tensors (01_sparse, 09_emulator_vs_backend, 03_block_reduction, 06_warp_shuffles, 07_cooperative_groups, 04_print_assert_bounds, 05_deadlock, 01_breakpoints, 02_agent_breakpoints, 01_cutok_tiles); `emulate` accepts `np.ndarray` (`HostArgument`), so the emulator side passes numpy arrays (verified on native Metal with a scratch kernel) and only a backend side, where an example has one, uses device tensors. The rest: `07_python_in_kernels` (Metal has no device assert), `11_cpu_backend` (builds `CPUTensor` views), `05_attach_to_process` (macOS task-port permission), `02_graphs` (Metal graphs cannot rebind).
- `tests/test_public_surface.py` L41 (`EXAMPLES`) globs `[0-9][0-9]_*/[0-9][0-9]_*.py`, which matches no example, so its import check is vacuous today; the pattern of `tests/examples/test_examples.py` is `m[0-9]*_*/**/[0-9][0-9]_*.py`.
**Deliver.**
- Per example: remove `from krn.compiler.api import CPUDevice` (and `CPUTensor`; annotate with `Tensor[T.f16, int, int]` from the root) and the assert; inputs via `device.to_device(np_array)`, outputs via `device.empty(...)`, reads via `await device.synchronize()` then `tensor.to_host()`; emulator-only examples use numpy arrays.
- Examples whose lesson is CPU-specific (`07_python_in_kernels`, `05_attach_to_process`, the CPU graph rebinding of `02_graphs`) select the CPU explicitly with `device = krn.device(0)`, which is what alias 0 is for and which has a real `neon` target on the Mac; any example that still cannot run on a device states the explained `TargetError` or permission message in its `Needs:` header line.
- `11_cpu_backend` (decided): it teaches the CPU backend through `device = krn.device(0)`, with batches built by `device.to_device(np_array)` and `device.empty(...)` and results read by `await device.synchronize()` and `tensor.to_host()`. Its `CPUTensor` annotations (L56-60, L73-77), `.array` writes (L66-69) and the `CPUTensor(c.array.reshape(-1))` view leave the example. The zero-copy view lesson moves to the runtime docs: a short section "Zero-copy host views" in `../krn.dev/src/content/docs/language/memory.md` (Proposed page), saying that a CPU tensor can wrap a contiguous numpy array without a copy and that device tensors cannot.
- `tests/test_public_surface.py`: the example glob fixed to the pattern above.
**Check.** From the projects root, for each file: `mb proc timeout 170 mb run --env krn env KRN_TARGET=apple_m4 python krn/krn.py/examples/<path>.py` and the same with `KRN_TARGET=avx512`; all 25 exit 0 on CPU, and on native Metal all except those with a named, explained blocker (`05_attach_to_process` without root). `rg -nP '(?<!np)(?<!numpy)(?<!shared)(?<!local)\.array\b|CPUDevice|CPUTensor' krn/krn.py/examples` prints nothing (today it lists exactly the 25 files; the `shared` and `local` lookbehinds keep the strings in `08_intrinsic_catalog.py` out). `mb run --env krn python -m pytest krn/krn.py/tests/test_public_surface.py -q -p no:cacheprovider` now collects every example. Failure case: an example that still imports `CPUDevice` shows up in the `rg` output and fails natively with `AssertionError` at its `isinstance(device, CPUDevice)` line. The `rg` check is the guard because `krn.compiler.api` stays in `PUBLIC_MODULES` until the public debug home lands.

### [-] Decided: Neon {#device-decision-neon .decision}

The CPU on arm64 hosts gets a real NEON target row; no nominal avx512. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Aliases {#device-decision-aliases .decision}

Every visible GPU adapter gets an alias even without a backend; using it raises an error naming the missing backend. Ordering: CPU first, then discrete GPUs, then integrated (silo: 0 CPU, 1 RTX 5080, 2 UHD 770). Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [-] Decided: Cpu lesson {#device-decision-cpu-lesson .decision}

11_cpu_backend teaches the CPU backend through `krn.device(0)` with `to_device`/`to_host`; the zero-copy view lesson moves to the runtime docs. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
